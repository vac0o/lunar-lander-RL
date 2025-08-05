import gym
import tensorflow as tf
import os
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.compat.v1.disable_eager_execution()


env = gym.make('LunarLander-v2')

agent = tf.keras.models.load_model('model_test.h5')
episode = 10
for e in range(episode):
    state = env.reset()
    score = 0
    max_steps = 3000
    for i in range(max_steps):
        state = np.reshape(state, (1, 8))
        action = np.argmax(agent.predict(state)[0])
        env.render()
        state, reward, done, _ = env.step(action)
        if done:
            print("episode: {}/{}, score: {}".format(e, episode, score))
            break
