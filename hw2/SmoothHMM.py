import numpy as np
import sys

transition_matrix = np.array([[0.7, 0.3],
                              [0.4, 0.6]])
sensor_matrix = np.array([[0.9, 0.1],
                          [0.3, 0.7]])

prior = np.array([0.5,0.5])

def normalize(x):
    s = 0
    for x_ in x:
        s += x_
    alpha = 1/s
    return np.multiply(x, alpha)

def smoothHMM(n, evidence_matrix):
    forward = prior
    backward = np.array([1,1])
    forwards = []
    smoothed = [None] * n

    for i in range(n):
        evidence = evidence_matrix[i]
        prediction = np.matmul(transition_matrix, forward)
        
        sense = 0 if evidence else 1
        observation = sensor_matrix[:,sense]
        update = np.multiply(observation, prediction)
        forward = normalize(update)
        forwards.append(forward)

    for i in reversed(range(n)):
        forward = forwards[i]
        smoothed[i] = normalize(np.multiply(forward, backward))
        evidence = evidence_matrix[i]
        sense = 0 if evidence else 1
        observation = sensor_matrix[:,sense]
        update = np.multiply(observation, backward)
        backward = np.matmul(update, transition_matrix)

    return smoothed

if len(sys.argv) > 2:
    n = int(sys.argv[1])
    e = [True if arg == '1' else False for arg in sys.argv[2:]]
    print(smoothHMM(n,e))