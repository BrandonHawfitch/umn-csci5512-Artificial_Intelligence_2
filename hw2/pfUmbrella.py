import numpy as np
import random
import sys

transition_matrix = np.array([[0.7, 0.3],
                              [0.3, 0.7]])
sensor_matrix = np.array([[0.9, 0.1],
                          [0.2, 0.8]])

e1 = [True,True,False,True,True,False,True,True,False,True]

prior = np.array([0.5,0.5])


def pfUmbrella(numSamples, numSteps, evidence):
    samples = np.array([[sample(prior)] for _ in range(numSamples)])

    for i in range(0, numSteps):
        previous_slice = samples[:,i]
        current_evidence = evidence[i]

        current_slice = [[x] for x in particleFilter(numSamples, previous_slice, current_evidence)]
        samples = np.append(samples, current_slice, 1)

    samples = samples[1:,]
    # print(samples)
    count = 0
    for s in samples:
        if s[-1] == True:
            count += 1
    return count / numSamples

def particleFilter(numSamples, previous_slice, current_evidence):
    s = [None] * numSamples
    w = [None] * numSamples

    for i in range(0, numSamples):
        previous_state_index = 0 if previous_slice[i] else 1
        state_prob = transition_matrix[previous_state_index]
        s[i] = sample(state_prob)

        evidence_index = 0 if current_evidence else 1
        current_state_index = 0 if s[i] else 1
        w[i] = sensor_matrix[current_state_index][evidence_index]
    s = weightedSampleWithReplacement(numSamples, s, w)

    return s


def sample(p_vector):
    return random.random() <= p_vector[0]


def weightedSampleWithReplacement(numSamples, s, w):
    return random.choices(s, w, k = numSamples)

if len(sys.argv) > 2:
    num_samples = int(sys.argv[1])
    num_steps = int(sys.argv[2])
    evidence = [True if arg == '1' else False for arg in sys.argv[3:]]
    print(evidence)
    probs = []
    for i in range(10):
        p = pfUmbrella(num_samples,num_steps,evidence)
        probs.append(p)
    print("Variance ", np.var(probs))
    print("Mean ", np.mean(probs))
else:
    probs = []
    for i in range(10):
        p = pfUmbrella(100000,10,e1)
        probs.append(p)
    print("Variance ", np.var(probs))
    print("Mean ", np.mean(probs))