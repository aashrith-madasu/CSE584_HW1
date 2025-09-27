import gymnasium

import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical


# PPO Implementation
class PPO_Agent(nn.Module):
    def __init__(self, env):
        super(PPO_Agent, self).__init__()

        self.env = env
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n

        # Hyperparameters
        self.learning_rate = 0.0005
        self.gamma         = 0.98
        self.lmbda         = 0.95
        self.eps_clip      = 0.1
        self.K_epoch       = 3
        self.T_horizon     = 20

        self.data = []

        self.fc1   = nn.Linear(self.state_dim, 256)
        self.fc_pi = nn.Linear(256, self.action_dim)
        self.fc_v  = nn.Linear(256,1)
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.mseLoss = nn.MSELoss()

        self.scores = []

    def pi(self, x, softmax_dim = 0):
        x = F.relu(self.fc1(x))
        x = self.fc_pi(x)
        prob = F.softmax(x, dim=softmax_dim)
        return prob

    def v(self, x):
        x = F.relu(self.fc1(x))
        v = self.fc_v(x)
        return v

    def put_data(self, transition):
        self.data.append(transition)

    def make_batch(self):
        s_lst, a_lst, r_lst, s_prime_lst, prob_a_lst, done_lst = [], [], [], [], [], []
        for transition in self.data:
            s, a, r, s_prime, prob_a, done = transition

            s_lst.append(s)
            a_lst.append(a)
            r_lst.append([r])
            s_prime_lst.append(s_prime)
            prob_a_lst.append(prob_a)
            done_lst.append([int(done)])

        s,a,r,s_prime,done, prob_a = torch.tensor(s_lst, dtype=torch.float), torch.tensor(a_lst), \
                                          torch.tensor(r_lst), torch.tensor(s_prime_lst, dtype=torch.float), \
                                          torch.tensor(done_lst, dtype=torch.float), torch.tensor(prob_a_lst)
        self.data = []
        return s, a, r, s_prime, done, prob_a

    def optimize_model(self):
        s, a, r, s_prime, done, prob_a = self.make_batch()

        rewards = []
        discounted_r = 0
        for reward, d in zip(reversed(r), reversed(done)):
            if d:
                discounted_r = 0
            discounted_r = reward + self.gamma * discounted_r
            rewards.insert(0, discounted_r)  # insert in front, cannot use append

        rewards = torch.tensor(rewards, dtype=torch.float32)
        if rewards.shape[0]>1:  # a batch with size 1 will cause 0 std
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        rewards = rewards

        for _ in range(self.K_epoch):
            vs = self.v(s)
            advantage = rewards - vs.squeeze(dim=-1).detach()
            vs_target = rewards

            pi = self.pi(s, softmax_dim=-1)
            dist = Categorical(pi)
            dist_entropy = dist.entropy()
            log_p = dist.log_prob(a)
            ratio = torch.exp(log_p - torch.log(prob_a))  # a/b == exp(log(a)-log(b))

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1-self.eps_clip, 1+self.eps_clip) * advantage
            # loss = -torch.min(surr1, surr2) + F.smooth_l1_loss(self.v(s) , vs_target.detach()) - 0.01*dist_entropy
            loss = -torch.min(surr1, surr2) + 0.5*self.mseLoss(vs.squeeze(dim=-1) , vs_target.detach()) - 0.01*dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

    def train_main(self):

      score = 0.0
      self.scores.clear()
      print_interval = 20

      num_episodes = 50
      if torch.cuda.is_available() or torch.backends.mps.is_available():
        num_episodes = 600

      for i_episode in range(num_episodes):
          s, _ = self.env.reset()
          cum_reward = 0
          done = False

          for t in count():

              prob = self.pi(torch.from_numpy(s).float())
              m = Categorical(prob)
              a = m.sample().item()
              s_prime, r, term, trunc, info = self.env.step(a)
              # env.render()

              cum_reward += r

              self.put_data((s, a, r/100.0, s_prime, prob[a].item(), term))

              s = s_prime

              score += r
              if term or trunc:
                  break

          self.optimize_model()


          self.scores.append(
              (t+1) if self.env.spec.id == 'CartPole-v1' else
              cum_reward
          )

          if i_episode%20==0:
            plot_scores(self.scores, self.env.spec.id)


      plot_scores(self.scores, self.env.spec.id, show_result=True)
      plt.ioff()
      plt.show()





if __name__ == "__main__":
    
    Cartpole_Env = gymnasium.make("CartPole-v1")

    Cartpole_DQN = DQN_Agent(Cartpole_Env)
    Cartpole_PPO = PPO_Agent(Cartpole_Env)

    #------------------------------------------------

    Acrobot_Env = gymnasium.make('Acrobot-v1')

    Acrobot_DQN = DQN_Agent(Acrobot_Env)
    Acrobot_PPO = PPO_Agent(Acrobot_Env)