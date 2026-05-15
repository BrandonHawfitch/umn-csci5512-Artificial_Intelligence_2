import numpy as np
import sys

transition_matrix = np.array([[0.7, 0.3],
                              [0.4, 0.6]])
sensor_matrix = np.array([[0.9, 0.1],
                          [0.3, 0.7]])

e = [True, True, False, True, True]

prior = np.array([0.5,0.5])

def maxSeq(n, evidence_matrix):
    message = prior
    messages = []

    for i in range(n):
        evidence = evidence_matrix[i]
        sense = 0 if evidence else 1
        observation = sensor_matrix[:,sense]

        prediction = np.multiply(transition_matrix, message)
        prediction = np.max(prediction,1)
        
        message = np.multiply(observation, prediction)
        messages.append(message)

    best_path = [np.argmax(m) for m in messages]
    best_path = [0 if x == 1 else 1 for x in best_path]
    return best_path

if len(sys.argv) > 2:
    n = int(sys.argv[1])
    e = [True if arg == '1' else False for arg in sys.argv[2:]]
    print(maxSeq(n,e))
else:
    print(maxSeq(5,e))