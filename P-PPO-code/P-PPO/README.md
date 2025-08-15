# Influence of Gaussian Distribution on Performance Metrics in Continuous Reinforcement Learning


# Requirements

The source code requires the following packages to be installed:
 - python(3.6.13)
 - gym(0.19.0)
 - box2d(2.3.10)
 - matplotlib(3.34)
 - mujoco-py(1.50.1.56)
 - numpy(1.19.5）
 - matplotlib(3.3.4)
 - pandas(1.1.5)
 - torch(1.4.0)
 
 Some OpenAI Gym environments  require the MuJoCo physics engine. Please see the [MuJoCo website](https://mujoco.org/) for more information.

## Training
Simulations can be `run` by calling run on the command line. All the hyperparameters are already set in 'run', just select the training environment. See below for examples of running P-PPO on OpenAI Gym environments:
```
# env ：'Swimmer-v2','Reacher-v2','Walker2d-v2','HalfCheetah-v2'
for env in ['HalfCheetah-v3']:  
    if env == 'Swimmer-v3':  
        args.env_name = env  
        args.clip = 0.2  
        args.c_min = -1000  
        args.c_max = -0.4  
        args.scaling = 0.8  
    datestr = datetime.datetime.now().strftime('%Y-%m-%d')  
    reward_cols = []  
    record_dfs = pd.DataFrame(columns=['steps', 'reward'])  
    for i in range(args.num_parallel_run):  
        args.seed += 1  
        reward_record = pd.DataFrame(ppo(args))  
        record_dfs = record_dfs.merge(reward_record, how='outer', on='steps', suffixes=('', '_{}'.format(i)))  
        reward_cols.append('reward_{}'.format(i))
```
Hyperparameters can be changed to non-default values by using the relevant option on the command line.
## Evaluation
The results of simulations saved in the `P-PPO/` folder can be visualized by calling `plot=True` on the command line:
```
class args(object):  
    plot = True
```
By default, this command saves a plot of average performance throughout training in the `P-PPO/` folder.
## Ablation
ablation experiments can be visualized by calling `ablation_α=True` or `args.scaling = 1`:
```
network = ActorCritic(num_inputs, num_actions, layer_norm=args.layer_norm,ablation_α=True).to(device)
```
