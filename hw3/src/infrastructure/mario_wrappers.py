import cv2
import gym
import gym_super_mario_bros
import numpy as np
from gym import spaces
from gym.wrappers.frame_stack import FrameStack
from gym.wrappers.record_episode_statistics import RecordEpisodeStatistics
from gym_super_mario_bros.actions import RIGHT_ONLY
from nes_py.wrappers import JoypadSpace


class GrayscaleResizeEnv(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        self.observation_space = spaces.Box(0, 255, (84, 84), np.uint8)

    def observation(self, obs):
        grayscale = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return cv2.resize(grayscale, (84, 84), interpolation=cv2.INTER_AREA)


class SkipActionWrapper(gym.Wrapper):
    def step(self, ac):
        total_reward = 0

        for _ in range(4):
            obs, reward, done, info = self.env.step(ac)
            total_reward += reward

            if done:
                break

        return (obs, total_reward, done, info)


class StuckWrapper(gym.Wrapper):
    def __init__(self, env, patience: int = 100):
        super().__init__(env)

        self.best_x = 0
        self.stuck_counter = 0
        self.patience = patience

    def reset(self, **kwargs):
        self.best_x = 0
        self.stuck_counter = 0

        return self.env.reset(**kwargs)

    def step(self, ac):
        obs, reward, done, info = self.env.step(ac)

        if info["x_pos"] > self.best_x:
            self.best_x = info["x_pos"]
            self.stuck_counter = 0
        else:
            self.stuck_counter += 1

        if self.stuck_counter >= self.patience:
            done = True

        return obs, reward, done, info


class ClipRewardEnv(gym.RewardWrapper):
    def __init__(self, env):
        gym.RewardWrapper.__init__(self, env)

    def reward(self, reward):
        """Bin reward to {+1, 0, -1} by its sign."""
        return np.sign(reward)


def make_mario_env(env_name: str, eval: bool = False, render: bool = False):
    env = gym_super_mario_bros.make(env_name)
    env = JoypadSpace(env, RIGHT_ONLY)
    env = SkipActionWrapper(env)
    env = StuckWrapper(env)
    env = RecordEpisodeStatistics(env)
    env = ClipRewardEnv(env)
    env = GrayscaleResizeEnv(env)
    env = FrameStack(env, 4)

    return env
