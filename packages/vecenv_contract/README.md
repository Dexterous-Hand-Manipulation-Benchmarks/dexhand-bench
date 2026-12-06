# vecenv-contract

The interface that the vector envs of this benchmark (DexMachina, DexJoCo) implement, and a checker for it:

- `AUTORESET_SAME_STEP`: the autoreset mode of both envs (an episode that ends is reset inside the same `step`).
- `EndCauses`: base class of the per-env end-cause flags (`terminated`, `truncated`).
- `TorchVecEnv`: the protocol; its docstring is the specification of `step` and `info`.
- `BoxSpace`: a dependency-free observation/action space (`BoxLike` is the protocol it and a gymnasium `Box` satisfy).
- `check_vec_env(env, steps)`: steps an env with random actions and raises `VecEnvContractError` on the first violation.

Depends only on `torch`.

```
pip install "git+https://github.com/Dexterous-Hand-Manipulation-Benchmarks/dexhand-bench#subdirectory=packages/vecenv_contract"
```
