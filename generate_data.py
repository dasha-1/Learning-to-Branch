import utilities
# from nodesel_oracle import NodeselOracle
import glob
import os
from nodesel_oracle import NodeselOracle

def generate_set_cover_data(dir, num_problems, k=4, seed=42, n_rows=300, n_cols=600, density=0.1):
    instances = ecole.instance.SetCoverGenerator(n_rows=n_rows, n_cols=n_cols, density=density)
    os.makedirs(f'{dir}/instances', exist_ok=True)

    for instance_index in range(num_problems):
      instance = next(instances)
      instance_file = f"{dir}/instances/set-cover-{instance_index}.lp"
      instance.write_problem(instance_file)

      m_base = scip.Model()
      # m.setIntParam('display/verblevel', 0)
      m_base.readProblem(instance_file)
      m_base.optimize()
      solutions = m_base.getSols()
      if len(solutions) < k:
        print(instance_index, "not enough solutions")
        continue
      solutions = solutions[:min(k, len(solutions))]
      os.makedirs(f'{dir}/solutions', exist_ok=True)
      for sol_index, solution in enumerate(solutions):
          m_base.writeSol(solution, f'{dir}/solutions/{instance_index}-{sol_index}.sol')
      solution_files = sorted(glob.glob(f'{dir}/solutions/{instance_index}-*.sol'), key=lambda x: int(x.split('/')[-1][-5]))
      m_base.freeProb()
      m_base.freeTransform()

      m_oracle = scip.Model()
      m_oracle.setIntParam('display/verblevel', 0)
      m_oracle.readProblem(instance_file)
      utilities.init_scip_params(m_oracle, seed=seed, heuristics=False, presolving=False)

      solutions = []
      for solution_file in solution_files:
          if os.path.isfile(solution_file):
              solution = m_oracle.readSolFile(solution_file)
              solutions.append(solution)
      nodesel_oracle = NodeselOracle(m_oracle, solutions, instance_index, seed, out_dir=dir)
      m_oracle.includeNodesel(nodesel=nodesel_oracle,
                            name='sampler',
                            desc='Sampler for node selecting, uses RestartDFS on default',
                            stdpriority=999999,
                            memsavepriority=999999)

      m_oracle.optimize()
      m_oracle.freeProb()
      