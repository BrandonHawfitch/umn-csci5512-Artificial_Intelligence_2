import numpy as np
import random
import sys

transition_matrix = np.array([[0.7, 0.3],
                              [0.3, 0.7]])
sensor_matrix = np.array([[0.9, 0.1],
                          [0.2, 0.8]])

prior = np.array([0.5,0.5])

e1 = [True, True, False, True, True, False, True, True, False, True]

def lwUmbrella(numSamples, numSteps, evidence):
    t_weight = 0
    f_weight = 0
    for i in range(numSamples):
        sample, weight = weightedSample(evidence, numSteps)
        last_state = sample[-1]
        did_rain = last_state[0]
        if did_rain:
            t_weight += weight
        else:
            f_weight += weight
        
    norm = normalize([t_weight, f_weight])[0]
    return norm
        
def normalize(x):
    s = 0
    for x_ in x:
        s += x_
    alpha = 1/s
    return np.multiply(x, alpha)

def weightedSample(evidence, numSteps):
    events = []
    w = 1
    for j in range(numSteps):
        e_current = evidence[j]
        e_previous = None
        if j > 0:
            e_previous = evidence[j-1]
        else:
            e_previous = sample_probability(prior)

        event = []
        
        x1i = 0 if e_previous else 1
        x1p = transition_matrix[x1i]
        x1 = sample_probability(x1p)
        event.append(x1)

        xi = 0 if x1 else 1
        ei = 0 if e_current else 1
        wp = sensor_matrix[xi][ei]
        w = w * wp
        event.append(e_current)
        events.append(event)

    return (events, w)

def sample_probability(p_vector):
    return random.random() <= p_vector[0]

if len(sys.argv) > 2:
    num_samples = int(sys.argv[1])
    num_steps = int(sys.argv[2])
    evidence = [True if arg == '1' else False for arg in sys.argv[3:]]
    probs = []
    for i in range(10):
        p = lwUmbrella(num_samples,num_steps,evidence)
        probs.append(p)
    print("Variance ", np.var(probs))
    print("Mean ", np.mean(probs))
else:
    probs = []
    for i in range(10):
        p = lwUmbrella(100000,10,e1)
        probs.append(p)
    print("Variance ", np.var(probs))
    print("Mean ", np.mean(probs))
