import torch as torch
from random import choice, shuffle
import numpy as np
from torchvision.datasets import MNIST
from snntorch.spikevision.spikedata.nmnist import NMNIST
from tqdm import tqdm
import tonic
import os.path
import pickle

def myround(x, prec=2, base=.1):
  return round(base * round(float(x)/base),prec)

## Downloading MNIST

def download_mixed_MNIST_train_test() -> tuple:
    train_set = MNIST(root=".", download = True, train=True)
    test_set = MNIST(root=".", download = True, train=False)
    train_set.data = (train_set.data + 0.01) / 4  # normalizing
    test_set.data = (test_set.data + 0.01) / 4
    return (train_set.data, train_set.targets), (test_set.data, test_set.targets)


def download_separate_MNIST_train_test() -> tuple:
    train_set = MNIST(root=".", download = True, train=True)
    test_set = MNIST(root=".", download = True, train=False)
    train_set.data = (train_set.data + 0.01) / 4  # normalizing
    test_set.data = (train_set.data + 0.01) / 4
    train_sets = [[] for _ in range(10)]
    train_labels = [[] for _ in range(10)]
    test_sets = [[] for _ in range(10)]
    test_labels = [[] for _ in range(10)]
    for i in range(10):
        train_sets[i] += train_set.data[np.where(train_set.targets == i)[0], :, :]
        train_labels[i] += [i]*len(train_sets[i])
        test_sets[i] += test_set.data[np.where(test_set.targets == i)[0], :, :]
        test_labels[i] += [i]*len(test_sets[i])
    return (train_sets, train_labels),  (test_sets, test_labels)

## Downloading NMNIST

def download_mixed_NMNIST_train_test() -> tuple:
    NMNIST_train = tonic.datasets.NMNIST(save_to='.',train = True)
    NMNIST_test = tonic.datasets.NMNIST(save_to='.',train = False)
    if os.path.isfile(path = "./NMNIST_train_events.npy") == False:
        NMNIST_train_events = []
        NMNIST_train_times = []
        NMNIST_train_labels = []
        for events in tqdm(NMNIST_train, total = len(NMNIST_train)):
            events_vec = []
            times_vec = []
            NMNIST_train_labels += [events[1]]
            for event in events[0]:
                event_time = myround(event[2]/1000)
                if (event[3] == 1) & (event_time not in times_vec):
                    events_vec += [event[0]*34 + event[1]]
                    times_vec += [event_time]
            NMNIST_train_events += [events_vec]
            NMNIST_train_times += [times_vec]
        np.save(file = "NMNIST_train_events", arr = NMNIST_train_events)
        np.save(file = "NMNIST_train_times", arr = NMNIST_train_times)
        np.save(file = "NMNIST_train_labels", arr = NMNIST_train_labels)
    else:
        NMNIST_train_events = np.load("NMNIST_train_events.npy", allow_pickle = True)
        NMNIST_train_times = np.load("NMNIST_train_times.npy", allow_pickle = True)
        NMNIST_train_labels = np.load("NMNIST_train_labels.npy", allow_pickle = True)
    if os.path.isfile(path = "./NMNIST_test_events.npy") == False:
        NMNIST_test_events = []
        NMNIST_test_times = []
        NMNIST_test_labels = []
        for events in tqdm(NMNIST_test, total = len(NMNIST_test)):
            events_vec = []
            times_vec = []
            NMNIST_test_labels += [events[1]]
            for event in events[0]:
                event_time = myround(event[2]/1000)
                if (event[3] == 1) & (event_time not in times_vec):
                    events_vec += [event[0]*34 + event[1]]
                    times_vec += [event_time]
            NMNIST_test_events += [events_vec]
            NMNIST_test_times += [times_vec]
        np.save(file = "NMNIST_test_events", arr = NMNIST_test_events)
        np.save(file = "NMNIST_test_times", arr = NMNIST_test_times)
        np.save(file = "NMNIST_test_labels", arr = NMNIST_test_labels)
    else:
        NMNIST_test_events = np.load("NMNIST_test_events.npy", allow_pickle = True)
        NMNIST_test_times = np.load("NMNIST_test_times.npy", allow_pickle = True)
        NMNIST_test_labels = np.load("NMNIST_test_labels.npy", allow_pickle = True)
    return (NMNIST_train_events, NMNIST_train_times, NMNIST_train_labels), (NMNIST_test_events, NMNIST_test_times, NMNIST_test_labels)

## Getting shuffled train datasets of n classes and m samples per class
def get_shuffled_training_data(data_set: str = "MNIST", classes: list = [i for i in range(10)], samples_per_class: int = 100, NMNIST_events_pre_load: list = None, NMNIST_times_pre_load: list = None, NMNIST_labels_pre_load: list = None) -> tuple:
    if data_set == "MNIST":
        # MNIST training data
        (train_data, train_targets), (a, b) = download_mixed_MNIST_train_test()
        MNIST_train_data = []
        MNIST_train_labels = []
        for i in classes:
            idxs = np.random.choice(np.where(np.array(train_targets) == i)[0], size = samples_per_class, replace = False)
            MNIST_train_data += train_data[idxs]
            MNIST_train_labels += train_targets[idxs].tolist()
        zipped = list(zip(MNIST_train_data, MNIST_train_labels))
        shuffle(zipped)
        MNIST_train_data, MNIST_train_labels = zip(*zipped)
        return MNIST_train_data, list(MNIST_train_labels)
    elif data_set == "NMNIST":
        # NMNIST training data
        if (NMNIST_events_pre_load is not None) & (NMNIST_times_pre_load is not None) & (NMNIST_labels_pre_load is not None):
            train_events = NMNIST_events_pre_load
            train_times = NMNIST_times_pre_load
            train_targets = NMNIST_labels_pre_load
        else:
            (train_events, train_times, train_targets), (a, b, c) = download_mixed_NMNIST_train_test()
        NMNIST_train_events = []
        NMNIST_train_times = []
        NMNIST_train_labels = []
        for i in classes:
            idxs = np.random.choice(np.where(np.array(train_targets) == i)[0], size = samples_per_class, replace = False)
            NMNIST_train_events += train_events[idxs].tolist()
            NMNIST_train_times += train_times[idxs].tolist()
            NMNIST_train_labels += train_targets[idxs].tolist()
        zipped = list(zip(NMNIST_train_events, NMNIST_train_times, NMNIST_train_labels))
        shuffle(zipped)
        NMNIST_train_events, NMNIST_train_times, NMNIST_train_labels = zip(*zipped)
        return list(NMNIST_train_events), list(NMNIST_train_times), list(NMNIST_train_labels)
    else:
        raise ValueError(f"{data_set} is not a valid data set.")

## Getting shuffled test datasets of n classes and m samples per class
def get_shuffled_testing_data(data_set: str = "MNIST", classes: list = [i for i in range(10)], samples_per_class: int = 100, NMNIST_events_pre_load: list = None, NMNIST_times_pre_load: list = None, NMNIST_labels_pre_load: list = None) -> tuple:
    if data_set == "MNIST":
        # MNIST testing data
        (a, b), (test_data, test_targets) = download_mixed_MNIST_train_test()
        MNIST_test_data = []
        MNIST_test_labels = []
        for i in classes:
            idxs = np.random.choice(np.where(np.array(test_targets) == i)[0], size = samples_per_class, replace = False)
            MNIST_test_data += test_data[idxs]
            MNIST_test_labels += test_targets[idxs].tolist()
        zipped = list(zip(MNIST_test_data, MNIST_test_labels))
        shuffle(zipped)
        MNIST_test_data, MNIST_test_labels = zip(*zipped)
        return MNIST_test_data, list(MNIST_test_labels)
    elif data_set == "NMNIST":
        # NMNIST testing data
        if (NMNIST_events_pre_load is not None) & (NMNIST_times_pre_load is not None) & (NMNIST_labels_pre_load is not None):
            test_events = NMNIST_events_pre_load
            test_times = NMNIST_times_pre_load
            test_targets = NMNIST_labels_pre_load
        else:
            (a, b, c), (test_events, test_times, test_targets) = download_mixed_NMNIST_train_test()
        NMNIST_test_events = []
        NMNIST_test_times = []
        NMNIST_test_labels = []
        for i in classes:
            idxs = np.random.choice(np.where(np.array(test_targets) == i)[0], size = samples_per_class, replace = False)
            NMNIST_test_events += test_events[idxs].tolist()
            NMNIST_test_times += test_times[idxs].tolist()
            NMNIST_test_labels += test_targets[idxs].tolist()
        zipped = list(zip(NMNIST_test_events, NMNIST_test_times, NMNIST_test_labels))
        shuffle(zipped)
        NMNIST_test_events, NMNIST_test_times, NMNIST_test_labels = zip(*zipped)
        return list(NMNIST_test_events), list(NMNIST_test_times), list(NMNIST_test_labels)
    else:
        raise ValueError(f"{data_set} is not a valid data set.")
    
## Coordinate NMINST and MNIST sets so that they present the same digits at the same time
def coordinate_MNIST_NMNIST(MNIST_labels: list, NMNIST_events: list, NMNIST_times: list, NMNIST_labels: list) -> tuple:
    NMNIST_events_new = []
    NMNIST_times_new = []
    NMNIST_labels_new = []
    for l in MNIST_labels:
        j = 0
        while  (NMNIST_labels[j] != l):
            j += 1
        NMNIST_events_new += [NMNIST_events[j]]
        NMNIST_times_new += [NMNIST_times[j]]
        NMNIST_labels_new += [l]
        NMNIST_events = np.delete(NMNIST_events, j)
        NMNIST_times = np.delete(NMNIST_times, j)
        NMNIST_labels = np.delete(NMNIST_labels, j)
    return NMNIST_events_new, NMNIST_times_new, NMNIST_labels_new
