import time
import gymnasium as gym
from traffic_environment import TrafficEnv
import rl_planners
import rl_agents
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

algorithms = ["Value Iteration", "Policy Iteration", "Q-Learning", "SARSA"]
#reward_types = ["clear_intersection", "min_waittime", "min_total_cars"] #for comparing different rewards
#reward_types = ["clear_intersection", "clear_intersection_with_queue_bonus"] #for comparing reward_shaping
reward_types = ["min_waittime"] #for checking different terminal conditions

records = []

exceed_counts_all_episodes = []
average_cars_all_episodes = []
max_streaks_all_episodes = []
cumulative_rewards_all_episodes = []
episode_durations_all_episodes = []

hyperparam_sets = [
    {"gamma": 0.75, "alpha": 0.1, "epsilon_decay": 0.99},   # Baseline
    {"gamma": 0.9,  "alpha": 0.2, "epsilon_decay": 0.995},  # Greedy + Fast
    {"gamma": 0.5,  "alpha": 0.05,"epsilon_decay": 0.98},   # Cautious + Short
]


for algo in algorithms:
    for r in reward_types:
        env = TrafficEnv(reward_type=r, max_steps=500)
        
        # set the RL algorithm to plan or train an agent
        rl_algo = algo

        # initialize the agent and train it
        if rl_algo == "Value Iteration":
            agent = rl_planners.ValueIterationPlanner(env)
        elif rl_algo == "Policy Iteration":
            agent = rl_planners.PolicyIterationPlanner(env)
        elif rl_algo == "Q-Learning":
            agent = rl_agents.QLearningAgent(env, gamma=0.5, alpha=0.05, epsilon=1.0, epsilon_decay=0.98, episodes=1000)
            agent.train()

            #save learning curves
            os.makedirs("learning_curves", exist_ok=True)

            # Rewards per episode
            plt.plot(agent.episode_rewards, label=f"{rl_algo} - {r}")
            plt.xlabel("Episodes")
            plt.ylabel("Cumulative Reward per Episode")
            plt.title(f"Learning Curve ({rl_algo}, reward={r})")
            plt.legend()
            plt.savefig(f"learning_curves/{rl_algo}_{r}_rewards.png")
            plt.close()

            # Epsilon decay
            plt.plot(agent.epsilon_values, label=f"{rl_algo} - {r}")
            plt.xlabel("Episodes")
            plt.ylabel("Epsilon")
            plt.title(f"Epsilon Decay ({rl_algo}, reward={r})")
            plt.legend()
            plt.savefig(f"learning_curves/{rl_algo}_{r}_epsilon.png")
            plt.close()
        
        elif rl_algo == "SARSA":
            agent = rl_agents.SARSAgent(env, gamma=0.75, alpha=0.1, epsilon=1.0, epsilon_decay=0.99, episodes=1000)
            agent.train()

            #save learning curves
            os.makedirs("learning_curves", exist_ok=True)

            # Rewards per episode
            plt.plot(agent.episode_rewards, label=f"{rl_algo} - {r}")
            plt.xlabel("Episodes")
            plt.ylabel("Cumulative Reward per Episode")
            plt.title(f"Learning Curve ({rl_algo}, reward={r})")
            plt.legend()
            plt.savefig(f"learning_curves/{rl_algo}_{r}_rewards.png")
            plt.close()

            # Epsilon decay
            plt.plot(agent.epsilon_values, label=f"{rl_algo} - {r}")
            plt.xlabel("Episodes")
            plt.ylabel("Epsilon")
            plt.title(f"Epsilon Decay ({rl_algo}, reward={r})")
            plt.legend()
            plt.savefig(f"learning_curves/{rl_algo}_{r}_epsilon.png")
            plt.close()


        # TODO: Initialize variables to track performance metrics
        # Metrics to include:
        # 1. Count of instances where car count exceeds critical thresholds (N total cars or M in any direction)
        # 2. Average number of cars waiting at the intersection in all directions during a time period
        # 3. Maximum continuous time where car count remains below critical thresholds

        max_eval_episodes = 100   # how many evaluation episodes you want to run
        for ep in range(max_eval_episodes):
            print(f"\n=== Starting evaluation episode {ep+1}/{max_eval_episodes} ===\n")



            exceed_count = 0
            cars_total = 0
            max_continuous_time_current = 0
            max_continuous_time_overall = 0

            # reset the environment and get the initial observation
            observation, info = env.reset(seed=42), {}

            # TODO: Initialize variables to track environment metrics
            # Example: cumulative rewards, episode duration, etc.
            cumulative_rewards = 0
            episode_duration = 0


            # set light state variables
            RED, GREEN = 0, 1

            # run the environment until terminated or truncated
            terminated, truncated = False, False
            while (not terminated and not truncated):
                # use the agent's policy to choose an action
                action = agent.choose_action(observation)
                # step through the environment with the chosen action
                observation, reward, terminated, truncated, info = env.step(action)


                # TODO: Update variables to calculate performance and environment metrics based on the new observation
                

                ns, ew, light = tuple(observation)
                light_color = "GREEN" if light == GREEN else "RED"

                cumulative_rewards += reward
                cars = ns + ew
                if cars > env.max_cars_total or ns > env.max_cars_dir or ew > env.max_cars_dir:
                    exceed_count +=1
                    max_continuous_time_current = 0
                else: 
                    max_continuous_time_current +=1
                    if max_continuous_time_overall <= max_continuous_time_current:
                        max_continuous_time_overall = max_continuous_time_current
                episode_duration += 1
                cars_total += cars
                average_cars_waiting = round((cars_total / episode_duration), 1)

                # print the current state
                print(f"Step: {env.current_step}, NS Cars: {ns}, EW Cars: {ew}, Light NS: {light_color}, Reward: {reward}, Terminated: {terminated}, Truncated: {truncated}")
                # render the environment at each step
                #env.render()
                # add a delay to slow down the rendering for better visualization
                # time.sleep(0.8)

                # reset the environment if terminated or truncated
                if terminated or truncated:
                    print("\nTERMINATED OR TRUNCATED, RESETTING...\n")

                    # TODO: Update metrics for completed episode

                    print("EPISODE METRICS")
                    print(f"Episode duration: {episode_duration}")
                    print(f"Cumulative reward: {cumulative_rewards}")
                    print(f"Number of threshold exceeds: {exceed_count}")
                    print(f"Average number of cars waiting: {average_cars_waiting}")
                    print(f"Maximum continuous time below critical thresholds: {max_continuous_time_overall}")

                    records.append({
                    "algorithm": rl_algo,
                    "reward_type": r,
                    "episode": ep,
                    "cumulative_reward": cumulative_rewards,
                    "duration": episode_duration,
                    "threshold_exceeds": exceed_count,
                    "avg_cars": average_cars_waiting,
                    "max_safe_streak": max_continuous_time_overall
                    })

                    # observation, info = env.reset(), {}

                    # TODO: Reset tracking variables for the new episode

                    exceed_count = 0
                    cars_total = 0
                    max_continuous_time_current = 0
                    max_continuous_time_overall = 0
                    cumulative_rewards = 0
                    episode_duration = 0

        # close the environment
        # env.render(close=True)

df = pd.DataFrame(records)
os.makedirs("evaluation_results", exist_ok=True)

df.to_csv("evaluation_results/results.csv", index=False)

summary = (
    df.groupby(["algorithm", "reward_type"])
      .agg(
          avg_reward=("cumulative_reward", "mean"),
          std_reward=("cumulative_reward", "std"),
          avg_cars=("avg_cars", "mean"),
          std_cars=("avg_cars", "std"),
          avg_exceeds=("threshold_exceeds", "mean"),
          std_exceeds=("threshold_exceeds", "std"),
          avg_safe_streak=("max_safe_streak", "mean"),
          std_safe_streak=("max_safe_streak", "std"),
          avg_duration=("duration", "mean"),
          std_duration=("duration", "std"),
      )
      .reset_index()
)
summary.to_csv("evaluation_results/summary.csv", index=False)



