"""Real Ray actor lifetime, retry fencing and item/group failure boundaries."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

import rayorch as ro
from rayorch._execution.executor import Executor
from rayorch._execution.ray_backend import _RayWorkerActor
from rayorch import ItemOutcome, OutputIssue
from rayorch.failures import RecordFailure


@pytest.fixture(scope="module", autouse=True)
def ray_runtime():
    import ray

    started_here = not ray.is_initialized()
    if started_here:
        ray.init(
            address=os.environ.get("RAY_ADDRESS", "local"),
            include_dashboard=False,
        )
    yield
    if started_here:
        ray.shutdown()


class PersistentIdentity:
    def __init__(self) -> None:
        self.identity = os.getpid()

    def run(self, values):
        return [(value, self.identity) for value in values]


class IdentityPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.identity = ro.RayModule(PersistentIdentity).ray_options(
            batch_size=3,
            replicas=1,
            num_cpus=0,
        )

    def forward(self, values):
        return self.identity(values)


def test_persistent_actor_is_shared_by_multiple_input_batches():
    with Executor(IdentityPipeline()) as executor:
        result = executor.run(range(15), input_batch_size=4, max_active_input_batches=3)

    assert [value for value, _ in result.outputs] == list(range(15))
    assert len({identity for _, identity in result.outputs}) == 1
    assert result.actor_count == 1
    assert result.peak_active_input_batches == 3
    assert len(result.input_batches) == 4
    assert all(input_batch.grain_count > 0 for input_batch in result.input_batches)
    assert result.released_values > 0
    assert executor.store._cache == {}


def test_run_convenience_manages_one_executor_lifetime():
    result = ro.run(
        IdentityPipeline(),
        [1, 2, 3],
        input_batch_size=2,
        max_active_input_batches=2,
    )

    assert [value for value, _ in result.outputs] == [1, 2, 3]
    assert result.actor_count == 1


def test_pipeline_run_convenience_manages_one_executor_lifetime():
    result = IdentityPipeline().run(
        [1, 2, 3],
        input_batch_size=2,
        max_active_input_batches=2,
    )

    assert [value for value, _ in result.outputs] == [1, 2, 3]
    assert result.actor_count == 1
    assert result.peak_active_input_batches == 2


class SharedStatefulStages:
    def __init__(self) -> None:
        self.identity = os.getpid()

    def run(self, values, *, stage):
        if stage == "prepare":
            return [(value + 1, self.identity) for value in values]
        if stage == "finish":
            return [
                (value * 2, producer, self.identity)
                for value, producer in values
            ]
        raise ValueError(f"unknown stage: {stage}")


class SharedActorPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.stages = ro.RayModule(SharedStatefulStages).ray_options(
            replicas=1,
            num_cpus=0,
            batch_size=7,
        )

    def forward(self, values):
        prepared = self.stages(values, stage="prepare")
        return self.stages(prepared, stage="finish")


def test_two_dag_stages_share_one_stateful_actor_without_losing_lineage():
    with Executor(SharedActorPipeline()) as executor:
        result = executor.run(
            range(40),
            input_batch_size=8,
            max_active_input_batches=4,
        )

    assert [value for value, _, _ in result.outputs] == [
        (value + 1) * 2 for value in range(40)
    ]
    assert all(producer == consumer for _, producer, consumer in result.outputs)
    assert result.actor_count == 1
    assert len(result.calls) == 2
    assert all(metrics.rpcs > 0 for metrics in result.calls)


def test_nested_filtered_groups_reach_downstream_worker_with_empty_parents():
    class Identity:
        def run(self, values):
            return values

    class Keep:
        def run(self, values):
            return [True for _ in values]

    class NestedFiltered(ro.Pipeline):
        def __init__(self):
            self.identity = ro.RayModule(Identity).ray_options(num_cpus=0)
            self.keep = ro.RayModule(Keep).ray_options(num_cpus=0)

        def forward(self, roots):
            documents = ro.F.expand(self.identity(roots))
            pages = ro.F.expand(self.identity(documents))
            regions = ro.F.expand(self.identity(pages))
            selected = ro.F.filter(ro.F.reduce(regions), self.keep(pages))
            collected = ro.F.reduce(ro.F.reduce(selected))
            return collected, self.identity(collected)

    roots = [[], [[], [[1]]], [[[]], [[2], [3]]]]
    result = ro.run(
        NestedFiltered(), roots, input_batch_size=1, max_active_input_batches=2,
    )

    assert result.outputs == (roots, roots)


def test_empty_input_and_repeated_runs_keep_metrics_scopes_explicit():
    with Executor(IdentityPipeline()) as executor:
        empty = executor.run([])
        first = executor.run([1, 2])
        second = executor.run([3])

    assert empty.outputs == []
    assert empty.input_batches[0].entity_count == 0
    assert empty.calls[0].rpcs == 0
    assert first.outputs[0][0] == 1
    assert second.outputs[0][0] == 3
    assert first.calls[0].rpcs == 1
    assert second.calls[0].rpcs == 1
    assert first.outputs[0][1] == second.outputs[0][1]


def test_run_does_not_probe_udf_diagnostics_between_runs():
    class BusinessOnly:
        def __init__(self):
            self.audit_reads = 0

        def __getattr__(self, name):
            if name in {
                "batch_audit", "last_batch_audit",
                "last_table_batch_audit", "last_ocr_batch_audit",
            }:
                self.audit_reads += 1
            raise AttributeError(name)

        def run(self, values):
            return [(value, self.audit_reads) for value in values]

    class BusinessPipeline(ro.Pipeline):
        def __init__(self):
            self.call = ro.RayModule(BusinessOnly).ray_options(num_cpus=0)

        def forward(self, values):
            return self.call(values)

    with Executor(BusinessPipeline()) as executor:
        first = executor.run([1])
        second = executor.run([2])

    assert first.outputs == [(1, 0)]
    assert second.outputs == [(2, 0)]
    assert first.rpc_count == second.rpc_count == 1
    assert first.actor_count == second.actor_count == 1


def test_actor_class_is_wrapped_once_per_executor(monkeypatch):
    import ray

    wraps = 0
    original_remote = ray.remote

    def tracking_remote(*args, **kwargs):
        nonlocal wraps
        if args and args[0] is _RayWorkerActor:
            wraps += 1
        return original_remote(*args, **kwargs)

    monkeypatch.setattr(ray, "remote", tracking_remote)
    pipeline = IdentityPipeline()
    pipeline.identity = pipeline.identity.ray_options(replicas=3)
    with Executor(pipeline):
        pass

    assert wraps == 1


def test_synchronous_actor_construction_failure_cleans_partial_pool(monkeypatch):
    import ray

    created = []
    killed = []

    class ActorClass:
        def options(self, **options):
            return self

        def remote(self, *args):
            if created:
                raise RuntimeError("second actor construction failed")
            handle = object()
            created.append(handle)
            return handle

    monkeypatch.setattr(ray, "remote", lambda target: ActorClass())
    monkeypatch.setattr(
        ray,
        "kill",
        lambda handle, *, no_restart: killed.append(handle),
    )
    pipeline = IdentityPipeline()
    pipeline.identity = pipeline.identity.ray_options(replicas=2)

    with pytest.raises(RuntimeError, match="second actor construction failed"):
        Executor(pipeline)

    assert killed == created


class KeywordOnlyAdd:
    def run(self, values, *, increments):
        return [
            value + increment
            for value, increment in zip(values, increments)
        ]


class KeywordPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.call = ro.RayModule(KeywordOnlyAdd).ray_options(
            batch_size=4,
            num_cpus=0,
        )

    def forward(self, values, increments):
        return self.call(values, increments=increments)


def test_keyword_input_layout_survives_actor_boundary():
    with Executor(KeywordPipeline()) as executor:
        result = executor.run([1, 2, 3], [10, 20, 30])

    assert result.outputs == [11, 22, 33]


class CrashOnce:
    def __init__(self, marker: str) -> None:
        self.marker = Path(marker)

    def run(self, values):
        if not self.marker.exists():
            self.marker.write_text("crashed", encoding="utf-8")
            os._exit(17)
        return [value * 2 for value in values]


class CrashPipeline(ro.Pipeline):
    def __init__(self, marker: str) -> None:
        self.call = (
            ro.RayModule(CrashOnce)
            .pre_init(marker)
            .ray_options(
                batch_size=4,
                replicas=1,
                recovery=ro.RecoveryPolicy.abort(infra_retries=1),
                num_cpus=0,
                max_restarts=0,
            )
        )

    def forward(self, values):
        return self.call(values)


def test_actor_crash_replaces_actor_and_replays_same_grains(tmp_path):
    marker = tmp_path / "crash-once"
    with Executor(CrashPipeline(str(marker))) as executor:
        result = executor.run(range(4), input_batch_size=4)

    metrics = result.calls[0]
    assert result.outputs == [0, 2, 4, 6]
    assert metrics.actor_instances == 2
    assert metrics.grain_requeues == 4
    assert metrics.rpcs == 2


class SharedCrashOnce:
    def __init__(self, marker: str) -> None:
        self.marker = Path(marker)

    def run(self, values, *, stage):
        if stage == "prepare":
            if not self.marker.exists():
                self.marker.write_text("crashed", encoding="utf-8")
                os._exit(19)
            return [value + 1 for value in values]
        if stage == "finish":
            return [value * 2 for value in values]
        raise ValueError(f"unknown stage: {stage}")


class SharedCrashPipeline(ro.Pipeline):
    def __init__(self, marker: str) -> None:
        self.stages = (
            ro.RayModule(SharedCrashOnce)
            .pre_init(marker)
            .ray_options(
                replicas=1,
                batch_size=4,
                recovery=ro.RecoveryPolicy.abort(infra_retries=1),
                num_cpus=0,
                max_restarts=0,
            )
        )

    def forward(self, values):
        prepared = self.stages(values, stage="prepare")
        return self.stages(prepared, stage="finish")


def test_shared_actor_crash_rebuilds_pool_replica_and_retries_only_failed_call(
    tmp_path,
):
    marker = tmp_path / "shared-crash-once"
    with Executor(SharedCrashPipeline(str(marker))) as executor:
        result = executor.run(range(4), input_batch_size=4)

    prepare, finish = result.calls
    assert result.outputs == [2, 4, 6, 8]
    assert result.actor_count == 2
    assert prepare.actor_instances == finish.actor_instances == 2
    assert prepare.grain_requeues == 4
    assert finish.grain_requeues == 0
    assert prepare.rpcs == 2
    assert finish.rpcs == 1


class Render:
    def run(self, parents):
        return [[(parent, ordinal) for ordinal in range(3)] for parent in parents]


class FailOneLeaf:
    def run(self, leaves):
        return [
            RecordFailure(f"bad leaf {leaf}") if leaf == (1, 1) else leaf
            for leaf in leaves
        ]


class Assemble:
    def run(self, parents, groups):
        return list(zip(parents, groups))


class BadLeafPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.render = ro.RayModule(Render).ray_options(batch_size=8, num_cpus=0)
        self.transform = ro.RayModule(FailOneLeaf).ray_options(
            batch_size=16,
            num_cpus=0,
        )
        self.assemble = ro.RayModule(Assemble).ray_options(
            batch_size=8,
            num_cpus=0,
        )

    def forward(self, parents):
        leaves = ro.F.expand(self.render(parents))
        values = self.transform(leaves)
        return self.assemble(parents, ro.F.reduce(values))


def test_record_failure_suppresses_only_its_parent():
    with Executor(BadLeafPipeline()) as executor:
        result = executor.run([0, 1, 2], input_batch_size=1, max_active_input_batches=2)

    assert result.outputs[0] == (0, [(0, 0), (0, 1), (0, 2)])
    assert result.outputs[1] == OutputIssue(ItemOutcome.SUPPRESSED, "bad leaf (1, 1)")
    assert result.outputs[2] == (2, [(2, 0), (2, 1), (2, 2)])
    transform = next(
        metrics
        for metrics in result.calls
        if metrics.udf_name.endswith("FailOneLeaf")
    )
    assert transform.grain_dispatches == 9


class FailOneLeafGroup:
    def run(self, leaves):
        return [
            ro.GroupFailure(f"bad parent for {leaf}")
            if leaf == (1, 1)
            else leaf
            for leaf in leaves
        ]


class BadLeafGroupPipeline(ro.Pipeline):
    def __init__(self, *, transform_batch_size: int = 16) -> None:
        self.render = ro.RayModule(Render).ray_options(batch_size=8, num_cpus=0)
        self.transform = ro.RayModule(FailOneLeafGroup).ray_options(
            batch_size=transform_batch_size,
            num_cpus=0,
        )

    def forward(self, parents):
        leaves = ro.F.expand(self.render(parents))
        return self.transform(leaves)


def test_group_failure_suppresses_uncommitted_siblings_without_retry():
    with Executor(BadLeafGroupPipeline()) as executor:
        result = executor.run([0, 1, 2])

    assert result.outputs == [
        (0, 0),
        (0, 1),
        (0, 2),
        OutputIssue(ItemOutcome.SUPPRESSED, "bad parent for (1, 1)"),
        OutputIssue(ItemOutcome.FAILED, "bad parent for (1, 1)"),
        OutputIssue(ItemOutcome.SUPPRESSED, "bad parent for (1, 1)"),
        (2, 0),
        (2, 1),
        (2, 2),
    ]
    transform = next(
        metrics
        for metrics in result.calls
        if metrics.udf_name.endswith("FailOneLeafGroup")
    )
    assert transform.grain_dispatches == 9
    assert transform.grain_requeues == 0


def test_group_failure_lazily_skips_ready_sibling_without_deadlock():
    with Executor(BadLeafGroupPipeline(transform_batch_size=1)) as executor:
        result = executor.run([0, 1, 2])

    assert result.outputs == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),  # committed before the barrier; monotonic and not rolled back
        OutputIssue(ItemOutcome.FAILED, "bad parent for (1, 1)"),
        OutputIssue(ItemOutcome.SUPPRESSED, "bad parent for (1, 1)"),
        (2, 0),
        (2, 1),
        (2, 2),
    ]
    transform = next(
        metrics
        for metrics in result.calls
        if metrics.udf_name.endswith("FailOneLeafGroup")
    )
    assert transform.grain_dispatches == 8
    assert transform.grain_requeues == 0


class SlowSiblingGroup:
    def run(self, leaves):
        results = []
        for leaf in leaves:
            if leaf == (0, 0):
                time.sleep(1.0)
                results.append(leaf)
            elif leaf == (0, 1):
                results.append(ro.GroupFailure("bad parent"))
            else:
                results.append(leaf)
        return results


class LateSiblingPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.render = ro.RayModule(Render).ray_options(batch_size=1, num_cpus=0)
        self.transform = ro.RayModule(SlowSiblingGroup).ray_options(
            batch_size=1,
            replicas=2,
            num_cpus=0,
        )

    def forward(self, parents):
        return self.transform(ro.F.expand(self.render(parents)))


def test_group_failure_suppresses_success_from_another_in_flight_actor():
    with Executor(LateSiblingPipeline()) as executor:
        result = executor.run([0])

    assert result.outputs == [
        OutputIssue(ItemOutcome.SUPPRESSED, "bad parent"),
        OutputIssue(ItemOutcome.FAILED, "bad parent"),
        OutputIssue(ItemOutcome.SUPPRESSED, "bad parent"),
    ]
    transform = next(
        metrics
        for metrics in result.calls
        if metrics.udf_name.endswith("SlowSiblingGroup")
    )
    assert transform.grain_dispatches == 2
    assert transform.grain_requeues == 0


class MultiOutputFail:
    def run(self, values):
        return (
            [value * 10 for value in values],
            [
                RecordFailure("second output failed") if value == 2 else value * 100
                for value in values
            ],
        )


class MultiOutputPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.call = ro.RayModule(MultiOutputFail, num_outputs=2).ray_options(
            batch_size=8,
            num_cpus=0,
        )

    def forward(self, values):
        return self.call(values)


def test_record_failure_makes_all_outputs_of_one_grain_failed():
    with Executor(MultiOutputPipeline()) as executor:
        left, right = executor.run([1, 2, 3]).outputs

    assert left == [10, OutputIssue(ItemOutcome.FAILED, "second output failed"), 30]
    assert right == [100, OutputIssue(ItemOutcome.FAILED, "second output failed"), 300]


class FailFirstDispatch:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, values):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient UDF failure")
        return [(value, self.calls) for value in values]


class RetryPipeline(ro.Pipeline):
    def __init__(self, recovery: ro.RecoveryPolicy) -> None:
        self.call = ro.RayModule(FailFirstDispatch).ray_options(
            batch_size=2,
            replicas=1,
            recovery=recovery,
            num_cpus=0,
        )

    def forward(self, values):
        return self.call(values)


@pytest.mark.parametrize(
    ("recovery", "expected"),
    [
        (
            ro.RecoveryPolicy.retry_batch(max_retries=1),
            [(0, 2), (1, 2), (2, 3), (3, 3)],
        ),
        (
            ro.RecoveryPolicy.retry_tail(max_retries=1),
            [(0, 3), (1, 3), (2, 2), (3, 2)],
        ),
    ],
)
def test_udf_retry_policy_controls_immediate_or_tail_order(recovery, expected):
    with Executor(RetryPipeline(recovery)) as executor:
        result = executor.run(range(4))

    metrics = result.calls[0]
    assert result.outputs == expected
    assert metrics.rpcs == 3
    assert metrics.batch_sizes == (2, 2, 2)
    assert result.input_batches[0].grain_count == 4
    assert metrics.grain_dispatches == 6
    assert metrics.grain_requeues == 2
    assert metrics.actor_instances == 1


class PoisonValue:
    def run(self, values):
        if 2 in values:
            raise ValueError("poison value 2")
        return [value * 10 for value in values]


class IsolationPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.call = ro.RayModule(PoisonValue).ray_options(
            batch_size=4,
            recovery=ro.RecoveryPolicy.isolate_tail(),
            num_cpus=0,
        )

    def forward(self, values):
        return self.call(values)


def test_isolate_tail_commits_only_the_poison_singleton_as_failed():
    with Executor(IsolationPipeline()) as executor:
        result = executor.run(range(4))

    metrics = result.calls[0]
    assert result.outputs == [
        0, 10, OutputIssue(ItemOutcome.FAILED, "builtins.ValueError: poison value 2"), 30,
    ]
    assert metrics.rpcs == 6
    assert metrics.batch_sizes == (4, 4, 2, 2, 1, 1)
    assert metrics.grain_requeues == 10
    assert result.input_batches[0].grain_count == 4


class AlwaysUdfError:
    def run(self, values):
        raise ArithmeticError("deterministic UDF error")


class AbortPipeline(ro.Pipeline):
    def __init__(self) -> None:
        self.call = ro.RayModule(AlwaysUdfError).ray_options(
            batch_size=4,
            num_cpus=0,
        )

    def forward(self, values):
        return self.call(values)


def test_default_udf_policy_aborts_with_complete_dispatch_context():
    executor = Executor(AbortPipeline())
    with pytest.raises(ro.ExecutionError) as captured:
        executor.run(range(4))

    message = str(captured.value)
    assert "AlwaysUdfError" in message
    assert "UDF_ERROR" in message
    assert "ArithmeticError" in message
    assert "deterministic UDF error" in message
    assert "generation=0" in message
    assert executor._closed
    with pytest.raises(RuntimeError, match="Executor is closed"):
        executor.run(range(4))


class WrongCardinality:
    def __init__(self, marker: str) -> None:
        self.marker = Path(marker)

    def run(self, values):
        calls = int(self.marker.read_text()) if self.marker.exists() else 0
        self.marker.write_text(str(calls + 1), encoding="utf-8")
        return []


class ContractPipeline(ro.Pipeline):
    def __init__(self, marker: str) -> None:
        self.call = (
            ro.RayModule(WrongCardinality)
            .pre_init(marker)
            .ray_options(
                batch_size=4,
                recovery=ro.RecoveryPolicy.isolate_tail(),
                num_cpus=0,
            )
        )

    def forward(self, values):
        return self.call(values)


def test_worker_contract_error_is_readable_and_never_retried(tmp_path):
    marker = tmp_path / "contract-calls"
    with pytest.raises(ro.ExecutionError) as captured:
        with Executor(ContractPipeline(str(marker))) as executor:
            executor.run(range(4))

    message = str(captured.value)
    assert marker.read_text(encoding="utf-8") == "1"
    assert "WrongCardinality" in message
    assert "CONTRACT_ERROR" in message
    assert "expected 4 Grain rows, got 0" in message
    assert "PortRef" in message
    assert "GrainRef" in message
    assert "generation=0" in message
    assert "worker traceback" in message


class AlwaysCrash:
    def __init__(self, marker: str) -> None:
        self.marker = Path(marker)

    def run(self, values):
        crashes = int(self.marker.read_text()) if self.marker.exists() else 0
        self.marker.write_text(str(crashes + 1), encoding="utf-8")
        os._exit(19)


class ExhaustedInfrastructurePipeline(ro.Pipeline):
    def __init__(self, marker: str) -> None:
        self.call = (
            ro.RayModule(AlwaysCrash)
            .pre_init(marker)
            .ray_options(
                batch_size=4,
                recovery=ro.RecoveryPolicy.abort(infra_retries=1),
                num_cpus=0,
                max_restarts=0,
            )
        )

    def forward(self, values):
        return self.call(values)


def test_exhausted_infrastructure_budget_aborts_without_data_failure(tmp_path):
    marker = tmp_path / "always-crash"
    with pytest.raises(ro.ExecutionError) as captured:
        with Executor(ExhaustedInfrastructurePipeline(str(marker))) as executor:
            executor.run(range(4))

    message = str(captured.value)
    assert marker.read_text(encoding="utf-8") == "2"
    assert "AlwaysCrash" in message
    assert "INFRA_FAILURE" in message
    assert "generation=1" in message


def test_iter_batches_pulls_only_the_window_and_reuses_actors():
    from itertools import count

    seen = []

    def source():
        for i in count():
            seen.append(i)
            yield i

    with Executor(IdentityPipeline()) as executor:
        batches = executor.iter_batches(source(), input_batch_size=3, max_active_input_batches=2)
        assert not seen
        first = next(batches)
        assert [i for i, _ in first] == [0, 1, 2]
        assert seen == list(range(6))
        with pytest.raises(RuntimeError, match="already running"):
            executor.run([0])
        second = next(batches)
        assert seen == list(range(9))
        assert len({pid for _, pid in first + second}) == 1
        assert executor.peak_active_input_batches == 2
        assert executor.call_metrics()[0].batch_sizes == ()
        batches.close()
        with pytest.raises(RuntimeError, match="closed"):
            executor.run([0])


def test_iter_batches_order_and_alignment():
    with Executor(KeywordPipeline()) as executor:
        assert list(executor.iter_batches([], [])) == []
        rows = executor.iter_batches(iter(range(5)), (10 for _ in range(5)), input_batch_size=2)
        assert list(rows) == [[10, 11], [12, 13], [14]]
        assert executor.run(iter(range(3)), iter(range(3))).outputs == [0, 2, 4]
        with pytest.raises(ValueError, match="row-aligned"):
            list(executor.iter_batches(iter(range(4)), iter(range(3)), input_batch_size=2))


def test_iter_batches_on_pipeline_preserves_output_tree():
    class Two(ro.Pipeline):
        def forward(self, items):
            return items, (items, items)

    batches = Two().iter_batches(iter([1, 2, 3]), input_batch_size=2, max_active_input_batches=2)
    assert list(batches) == [([1, 2], ([1, 2], [1, 2])), ([3], ([3], [3]))]


def test_slow_head_limits_out_of_order_completions():
    class Straggler:
        def run(self, values):
            if values == [0]:
                time.sleep(0.25)
            return values

    class Ordered(ro.Pipeline):
        def forward(self, values):
            return ro.RayModule(Straggler).ray_options(replicas=2, num_cpus=0)(values)

    source = iter(range(12))
    batches = Ordered().iter_batches(source, input_batch_size=1, max_active_input_batches=3)
    assert next(batches) == [0]
    assert source.__length_hint__() == 9
    assert list(batches) == [[i] for i in range(1, 12)]
