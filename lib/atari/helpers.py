import numpy as np
import tensorflow as tf


def make_copy_params_op(v1_list, v2_list):
  """
  Creates an operation that copies parameters from variables in v1_list to
  variables in v2_list. The ordering of the variables in the lists must be
  identical.
  """
  v1_list = list(sorted(v1_list, key=lambda v: v.name))
  v2_list = list(sorted(v2_list, key=lambda v: v.name))

  update_ops = []
  for v1, v2 in zip(v1_list, v2_list):
    op = v2.assign(v1)
    update_ops.append(op)

  return update_ops


def copy_model_parameters(sess, estimator1, estimator2):
  """
  Copies the model parameters of one estimator to another.

  Args:
    sess: Tensorflow session instance
    estimator1: Estimator to copy the parameters from
    estimator2: Estimator to copy the parameters to
  """
  e1_params = [t for t in tf.trainable_variables() if t.name.startswith(estimator1.scope)]
  e2_params = [t for t in tf.trainable_variables() if t.name.startswith(estimator2.scope)]
  update_ops = make_copy_params_op(e1_params, e2_params)
  sess.run(update_ops)


class AtariEnvWrapper(object):
  """
  Wraps an Atari environment to end an episode when a life is lost.
  """
  def __init__(self, env):
    self.env = env

  def __getattr__(self, name):
    return getattr(self.env, name)

  def step(self, *args, **kwargs):
    lives_before = self.env.ale.lives()
    next_state, reward, done, info = self.env.step(*args, **kwargs)
    lives_after = self.env.ale.lives()

    # End the episode when a life is lost
    if lives_before > lives_after:
      done = True

    # Clip rewards to [-1,1]
    reward = max(min(reward, 1), -1)

    return next_state, reward, done, info

def atari_make_initial_state(state):
  return np.stack([state] * 4, axis=2)

def atari_make_next_state(state, next_state):
  return np.append(state[:,:,1:], np.expand_dims(next_state, 2), axis=2)