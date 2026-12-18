import asyncio
import inspect
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import yaml
from src.config import SWEBenchOrchestraConfig
from src.branching.scaling import IndependentBranchManager
from src.branching import BranchManager
from src.runners.swebench_orchestrator import SWEBenchOrchestra
from src.agents.planner_agent import PlannerAgent
from base.runtime.runner import LevelResult
from base.engine.async_llm import start_task_token_budget, record_task_token_usage, get_task_token_usage

C, E = 'conservative', 'exploratory'

class ScalingTests(unittest.TestCase):
    def test_config_roundtrip_and_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            for roles in ([C], [E], [C, E], [C, E] * 2, [C, E] * 4):
                p = Path(temp) / 'config.yaml'
                p.write_text(yaml.safe_dump(dict(planner_model='fake', implementer_model='fake', branch_profiles=roles, result_folder=temp, task_token_budget=1_000_000)))
                config = SWEBenchOrchestraConfig.load(p)
                orchestra = SWEBenchOrchestra(config)
                self.assertEqual(orchestra.branch_count, len(roles))
                identities = [orchestra._branch_identity(i) for i in range(len(roles))]
                self.assertEqual([x[1] for x in identities], roles)
                self.assertEqual(len(set(x[0] for x in identities)), len(roles))
                self.assertEqual(config.task_token_budget, 1_000_000)

    def test_default_two_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            config = SWEBenchOrchestraConfig(planner_model='fake', implementer_model='fake', result_folder=Path(temp))
            orchestra = SWEBenchOrchestra(config)
            self.assertEqual(orchestra.branch_count, 2)
            self.assertEqual(orchestra._branch_identity(0), (C, C))
            self.assertEqual(orchestra._branch_identity(1), (E, E))
            config.branch_profiles = [C, E]
            self.assertEqual(orchestra._branch_identity(0), (C, C))
            self.assertEqual(orchestra._branch_identity(1), (E, E))

    def test_invalid_roles(self):
        for roles in ([], [C] * 9, 'conservative', ['other']):
            with self.assertRaises(ValueError):
                SWEBenchOrchestraConfig(planner_model='fake', implementer_model='fake', branch_profiles=roles)

    def test_frontiers_roles_and_all_runtime_methods(self):
        for roles in ([C], [E], [C, E], [C, E] * 2, [C, E] * 4):
            manager = IndependentBranchManager('case', profiles=roles)
            before = [manager.policy_for(i).branch_id for i in range(len(roles))]
            self.assertEqual(len(set(before)), len(roles))
            for tid, role in enumerate(roles):
                policy = manager.policy_for(tid)
                reference = BranchManager('reference').policy_for(0 if role == C else 1)
                self.assertEqual(policy.prompt, reference.prompt)
                self.assertEqual(policy.direction, role)
                node = manager.expand(tid, plan={'solver': tid})
                manager.prune(node.branch_id, reason='test rejection')
                node = manager.expand(tid, plan={'solver': tid, 'accepted': True})
                manager.promote(node.branch_id)
                manager.observe(tid, {'private': tid})
                for other in range(tid + 1, len(roles)):
                    self.assertEqual(manager.policy_for(other).branch_id, before[other])

    def test_n1_planner_role_path_and_perbranch_budget_wiring(self):
        planner = inspect.getsource(PlannerAgent)
        self.assertIn('if self.n_threads > 1 or self.branch_manager is not None:', planner)
        source = inspect.getsource(SWEBenchOrchestra.run)
        self.assertIn('budget_per_thread = self.config.task_token_budget', source)
        self.assertIn('task_token_budget=budget_per_thread', source)

    def test_async_budget_isolation(self):
        async def branch(i):
            start_task_token_budget(1_000_000)
            record_task_token_usage(i * 100, i)
            await asyncio.sleep(0)
            usage = get_task_token_usage()
            self.assertEqual(usage['input_tokens'], i * 100)
            self.assertEqual(usage['output_tokens'], i)
        async def run():
            await asyncio.gather(*(branch(i) for i in range(8)))
        asyncio.run(run())

    def test_orchestrator_spawns_isolated_roles_with_shared_gate(self):
        for roles in ([C], [E], [C, E], [C, E] * 2, [C, E] * 4):
            captured = []
            class Env:
                async def reset(self):
                    pass
                async def close(self):
                    pass
            class FakeRunner:
                def __init__(self, **kwargs):
                    captured.append(kwargs)
                async def run(self, agent, env):
                    return LevelResult(model='fake', total_reward=0, steps=1, done=True, trace=[], cost=0)
            with tempfile.TemporaryDirectory() as temp:
                config = SWEBenchOrchestraConfig(planner_model='fake', implementer_model='fake', branch_profiles=roles, result_folder=Path(temp), gate_selection_mode='deterministic', task_token_budget=1_000_000)
                branches = []
                def make_env(level, thread_id):
                    branches.append((level["id"], thread_id))
                    return Env()

                orchestra = SWEBenchOrchestra(config, env_factory=make_env)
                with patch('src.runners.swebench_orchestrator.SWEBenchRunner', FakeRunner):
                    results = asyncio.run(orchestra.run([{'id': 'mock-case'}]))
                self.assertCountEqual(branches, [("mock-case", i) for i in range(len(roles))])
                self.assertEqual(len(captured), len(roles))
                self.assertEqual([k['worker_profile'] for k in captured], roles)
                self.assertEqual([k['task_token_budget'] for k in captured], [1_000_000] * len(roles))
                self.assertEqual(len({id(k['shared_lessons']) for k in captured}), 1)
                self.assertEqual(len({id(k['plan_regulator']) for k in captured}), len(roles))
                self.assertEqual(results['mock-case'].n_solvers_total, len(roles))

if __name__ == '__main__':
    unittest.main(verbosity=2)
