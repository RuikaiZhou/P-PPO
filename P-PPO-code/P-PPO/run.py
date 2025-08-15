import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from os.path import join as joindir
from os import makedirs as mkdir
import pandas as pd
import datetime
from p_ppo import *

RESULT_DIR = joindir('..', '.'.join(__file__.split('.')[:-1]))
mkdir(RESULT_DIR, exist_ok=True)

import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

class args(object):
    env_name = 'Hopper-v2'
    seed = 1234
    num_episode = 4000
    batch_size = 5000
    max_step_per_round = 2000
    gamma = 0.995
    lamda = 0.97
    log_num_episode = 1
    num_epoch = 10
    minibatch_size = 256
    clip = 0.2
    loss_coeff_value = 0.5
    loss_coeff_entropy = 0
    lr = 3e-4
    num_parallel_run = 5
    max_global_steps = 5000000

    # tricks
    schedule_adam = 'linear'
    schedule_clip = 'linear'
    layer_norm = True
    state_norm = True
    advantage_norm = True
    lossvalue_norm = True
    GPU = False
    plot = True

if __name__ == '__main__':

    # env ：'Swimmer-v3','InvertedDoublePendulum-v2','LunarLanderContinuous-v2'
    for env in ['Swimmer-v3']:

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
            reward_record = pd.DataFrame(p_ppo(args))
            record_dfs = record_dfs.merge(reward_record, how='outer', on='steps', suffixes=('', '_{}'.format(i)))
            reward_cols.append('reward_{}'.format(i))

        record_dfs = record_dfs.drop(columns='reward').sort_values(by='steps', ascending=True).ffill().bfill()
        record_dfs['reward_mean'] = record_dfs[reward_cols].mean(axis=1)
        record_dfs['reward_std'] = record_dfs[reward_cols].std(axis=1)
        record_dfs['reward_smooth'] = record_dfs['reward_mean'].ewm(span=500).mean()
        record_dfs['reward_smooth_std'] = record_dfs['reward_std'].ewm(span=500).mean()
        record_dfs.to_csv(joindir(RESULT_DIR, 'p-ppo-record-{}-{}.csv'.format(args.env_name, datestr)))

        # Plot
        if args.plot == True:
            plt.figure(figsize=(12, 6))
            plt.plot(record_dfs['steps'], record_dfs['reward_smooth'], label='reward')
            plt.fill_between(record_dfs['steps'], record_dfs['reward_smooth'] - record_dfs['reward_smooth_std'],
                         record_dfs['reward_smooth'] + record_dfs['reward_smooth_std'], color='b', alpha=0.2)
            plt.legend()
            plt.xlabel('steps of env interaction (sample complexity)')
            plt.ylabel('average reward')
            plt.title('PPO_improvement_1 on {}'.format(args.env_name))
            plt.savefig(joindir(RESULT_DIR, 'p-ppo-{}-{}.pdf'.format(args.env_name, datestr)))

