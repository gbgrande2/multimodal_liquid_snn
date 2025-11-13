from brian2 import *
import torch as torch
import numpy as np
from sklearn.manifold import MDS
from sklearn.decomposition import PCA
from umap import UMAP
from tqdm import tqdm
import pandas as pd

def rank(x: list) -> list:
    # Sort values i = 0, 1, 2, .. using x[i] as key
    y = sorted(range(len(x)), key = lambda i: x[i])
    # Map each value of x to a rank. If a value is already associated with a
    # rank, the rank is updated. Iterate in reversed order so we get the
    # smallest rank for each value.
    rank = { x[y[i]]: i for i in range(len(y) -1, -1 , -1) }
    # Remove gaps in the ranks
    kv = sorted(rank.items(), key = lambda p: p[1])
    for i in range(len(kv)):
        kv[i] = (kv[i][0], i)
    rank = { p[0]: p[1] for p in kv }
    # Pre allocate a array to fill with ranks
    r = np.zeros((len(x),), dtype=np.int)
    for i, v in enumerate(x):
        r[i] = rank[v]
    return r

def full_network_testing(MNIST_relative_rates: list, NMNIST_relative_rates: list, labels: list) -> tuple:
    accuracy_count = 0
    MNIST_count = 0
    mislabels = []
    conf_mat = np.zeros(shape = (len(np.unique(ar = np.array(labels))), len(np.unique(ar = np.array(labels))))) # rows = predicted, cols = actual
    ranks = rank(labels)
    for i, label in tqdm(enumerate(labels)):
        if MNIST_relative_rates[i][0] >= NMNIST_relative_rates[i][0]:
            predicted_label = int(MNIST_relative_rates[i][1])
            MNIST_count += 1
        else:
            predicted_label = int(NMNIST_relative_rates[i][1])
        if predicted_label == label:
            accuracy_count += 1
            conf_mat[ranks[i], ranks[i]] += 1 
        else:
            mislabels += [(predicted_label, label)]
            conf_mat[predicted_label, ranks[i]] += 1
    return accuracy_count/len(labels), conf_mat/len(labels), MNIST_count/len(labels), mislabels

class MNIST_network:
    def __init__(
        self,

        input_dim: int = 28 * 28,
        liquid_dim: int = 1000,
        competition_dim: int = 400,

        record_input_spikes: bool = False,
        record_liquid_spikes_exc: bool = False,
        record_liquid_spikes_inh: bool = False,
        record_competition_spikes: bool = False,

        input_excitatory_prob: float = 0.2,
        input_inhibitory_prob: float = 0.0,
        excitatory_inhibitory_ratio: float = 0.8,
        excitatory_excitatory_prob: float = 0.4,
        excitatory_inhibitory_prob: float = 0.4,
        inhibitory_excitatory_prob: float = 0.5,
        inhibitory_inhibitory_prob: float = 0.0,
        excitatory_competition_prob: float = 1,
        inhibitory_competition_prob: float = 0.0,

        excitatory_threshold: float = -52,
        excitatory_reset: float = -65,
        excitatory_rest: float = -65,
        excitatory_equilibrium_potential: float = 0,
        excitatory_gt: float = 1,
        excitatory_tau: float = 100,
        excitatory_refractory: float = 5,
        
        inhibitory_threshold: float = -40,
        inhibitory_reset: float = -45,
        inhibitory_rest: float = -60,
        inhibitory_equilibrium_potential_e: float = -100,
        inhibitory_equilibrium_potential_i: float = -85,
        inhibitory_gt: float = 2,
        inhibitory_tau: float = 10,
        inhibitory_refractory: float = 2,
        
        competition_threshold_delta: float = 0.05,
        competition_threshold_tau: float = 1000,

        normal_learning_rate: float = 0.05,
        w_max: float = 1,
        w_inhibition: float = 1,
        pre_tau: float = 20,
        post_tau: float = 20,
        pre_target: float = 0.4,
        STDP_dependence_mu: float = 1,
        STDP_dependence_beta: float = 0.2,
        time_to_recognize: int = 350,
        extra_time: int = 150,
        rate_conversion: float = 1,

    ) -> None:
        self.input_dim = input_dim
        self.liquid_dim = liquid_dim
        self.competition_dim = competition_dim

        self.record_input_spikes = record_input_spikes
        self.record_liquid_spikes_exc = record_liquid_spikes_exc
        self.record_liquid_spikes_inh = record_liquid_spikes_inh
        self.record_competition_spikes = record_competition_spikes

        self.input_excitatory_prob = input_excitatory_prob
        self.input_inhibitory_prob = input_inhibitory_prob
        self.excitatory_inhibitory_ratio = excitatory_inhibitory_ratio
        self.excitatory_excitatory_prob = excitatory_excitatory_prob
        self.excitatory_inhibitory_prob = excitatory_inhibitory_prob
        self.inhibitory_excitatory_prob = inhibitory_excitatory_prob
        self.inhibitory_inhibitory_prob = inhibitory_inhibitory_prob
        self.excitatory_competition_prob = excitatory_competition_prob
        self.inhibitory_competition_prob = inhibitory_competition_prob

        self.excitatory_threshold = excitatory_threshold
        self.excitatory_reset = excitatory_reset
        self.excitatory_rest = excitatory_rest
        self.excitatory_equilibrium_potential = excitatory_equilibrium_potential
        self.excitatory_gt = excitatory_gt
        self.excitatory_tau = excitatory_tau
        self.excitatory_refractory = excitatory_refractory
        self.inhibitory_threshold = inhibitory_threshold
        self.inhibitory_reset = inhibitory_reset
        self.inhibitory_rest = inhibitory_rest
        self.inhibitory_equilibrium_potential_e = inhibitory_equilibrium_potential_e
        self.inhibitory_equilibrium_potential_i = inhibitory_equilibrium_potential_i
        self.inhibitory_gt = inhibitory_gt
        self.inhibitory_tau = inhibitory_tau
        self.inhibitory_refractory = inhibitory_refractory

        self.competition_threshold_delta = competition_threshold_delta
        self.std_comp_thresh_del = self.competition_threshold_delta
        self.competition_threshold_tau = competition_threshold_tau

        self.normal_learning_rate = normal_learning_rate
        self.w_max = w_max
        self.w_inhibition = w_inhibition
        self.pre_tau = pre_tau
        self.post_tau = post_tau
        self.pre_target = pre_target
        self.STDP_dependence_mu = STDP_dependence_mu
        self.STDP_dependence_beta = STDP_dependence_beta
        self.time_to_recognize = time_to_recognize
        self.extra_time = extra_time
        self.rate_conversion = rate_conversion

        # Defining network
        self.network = Network()
        seed(seed = 42)

    def initialize_network(
        self,
        STDP: str = "one_sided_stdDIEHL",
        variable_learning_rate: bool = True,
    ) -> None:

        # INPUT TO LIQUID INITIALIZATION

        # Defining dynamics
        self.excitatory_dynamics = f"""
            dV/dt = (({self.excitatory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_e} * mV - V))/({self.excitatory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
        """
        self.inhibitory_dynamics = f"""
            dV/dt = (({self.inhibitory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_i} * mV - V))/({self.inhibitory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
        """
        self.static_weights = f"""
            w : 1
        """
        self.excitatory_weights_integration = f"""
            gE_post += w 
        """
        self.inhibitory_weights_integration = f"""
            gI_post += w 
        """

        # Defining layers
        self.input_layer = PoissonGroup(
            N=self.input_dim, rates=[0] * self.input_dim * Hz
        )
        self.input_spikes = SpikeMonitor(
            source=self.input_layer,
            record=self.record_input_spikes,
        )
        self.liquid_layer_exc = NeuronGroup(
            N=int(self.liquid_dim * self.excitatory_inhibitory_ratio),
            model=self.excitatory_dynamics,
            method="euler",
            threshold=f"V >= {self.excitatory_threshold}*mV",
            reset=f"V = {self.excitatory_reset}*mV",
            refractory=f"{self.excitatory_refractory}*ms",
        )
        self.liquid_layer_exc.V = (self.excitatory_rest) * mV
        self.liquid_layer_exc.gE = 0
        self.liquid_layer_exc.gI = 0
        self.liquid_layer_inh = NeuronGroup(
            N=self.liquid_dim - int(self.liquid_dim * self.excitatory_inhibitory_ratio),
            model=self.inhibitory_dynamics,
            method="euler",
            threshold=f"V >= {self.inhibitory_threshold}*mV",
            reset=f"V = {self.inhibitory_reset}*mV",
            refractory=f"{self.inhibitory_refractory}*ms",
        )
        self.liquid_layer_inh.V = (self.inhibitory_rest) * mV
        self.liquid_layer_inh.gE = 0
        self.liquid_layer_inh.gI = 0
        self.liquid_spikes_exc = SpikeMonitor(
            source = self.liquid_layer_exc,
            record = self.record_liquid_spikes_exc,
        )
        self.liquid_spikes_inh = SpikeMonitor(
            source = self.liquid_layer_inh,
            record = self.record_liquid_spikes_inh,
        )

        # Defining synapses
        self.input_to_liquid_exc_synapse = Synapses(
            source=self.input_layer,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.input_to_liquid_exc_synapse.connect(p = self.input_excitatory_prob)
        self.input_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.input_to_liquid_inh_synapse = Synapses(
            source=self.input_layer,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.input_to_liquid_inh_synapse.connect(p = self.input_inhibitory_prob)
        self.input_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_liquid_exc_synapse = Synapses(
            source=self.liquid_layer_exc,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.liquid_exc_to_liquid_exc_synapse.connect(
            condition="i!=j",
            p=self.excitatory_excitatory_prob,
        )
        self.liquid_exc_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_liquid_inh_synapse = Synapses(
            source=self.liquid_layer_exc,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.liquid_exc_to_liquid_inh_synapse.connect(
            p=self.excitatory_inhibitory_prob,
        )
        self.liquid_exc_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"
        self.liquid_inh_to_liquid_exc_synapse = Synapses(
            source=self.liquid_layer_inh,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.liquid_inh_to_liquid_exc_synapse.connect(
            p=self.inhibitory_excitatory_prob,
        )
        self.liquid_inh_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.liquid_inh_to_liquid_inh_synapse = Synapses(
            source=self.liquid_layer_inh,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.liquid_inh_to_liquid_inh_synapse.connect(
            condition="i!=j",
            p=self.inhibitory_inhibitory_prob,
        )
        self.liquid_inh_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"

        # Adding to network
        self.network.add(
            self.input_layer,
            self.liquid_layer_exc,
            self.liquid_layer_inh,
            self.input_to_liquid_exc_synapse,
            self.input_to_liquid_inh_synapse,
            self.liquid_exc_to_liquid_exc_synapse,
            self.liquid_exc_to_liquid_inh_synapse,
            self.liquid_inh_to_liquid_exc_synapse,
            self.liquid_inh_to_liquid_inh_synapse,
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
        )

        # LIQUID TO COMPETITION INITIALIZATION

        # Defining competition neuron dynamics
        self.competition_dynamics = f"""
            dV/dt = (({self.excitatory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_e} * mV - V))/({self.excitatory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
            dthreshold/dt = -(threshold - {self.excitatory_threshold}*mV)/({self.competition_threshold_tau}*ms) : volt
        """
        self.competition_threshold_adaptive_reset = f"""
            V = {self.excitatory_reset}*mV
            threshold += {self.competition_threshold_delta}*mV
        """
        
        # Defining STDP dynamics
        if variable_learning_rate == True:
            if STDP == "one_sided_CFN":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w 
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + (current_learning_rate/(post + 1))*(pre/({self.pre_tau}) - w), 0, {self.w_max})
                """
            elif STDP == "one_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + (current_learning_rate/(post + 1))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "one_sided_expDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100)/(post + 1))*(pre*exp(-{self.STDP_dependence_beta})-{self.pre_target}*exp(-{self.STDP_dependence_beta}*({self.w_max}-w))), 0, {self.w_max})
                """
            elif STDP == "two_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                    w = clip(w - current_learning_rate*post*w**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100)/(post + 1))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            else:
                raise ValueError(f"{STDP} is not an allowed STDP type.")
        else:
            if STDP == "one_sided_CFN":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w 
                """
                self.post_synapse_exc = f"""
                    w = clip(w + (current_learning_rate)*(pre/({self.pre_tau}) - w), 0, {self.w_max})
                """
            elif STDP == "one_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    w = clip(w + (current_learning_rate)*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "one_sided_expDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    w = clip(w + ((current_learning_rate/100))*(pre*exp(-{self.STDP_dependence_beta})-{self.pre_target}*exp(-{self.STDP_dependence_beta}*({self.w_max}-w))), 0, {self.w_max})
                """
            elif STDP == "two_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                    w = clip(w - current_learning_rate*post*w**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "test_DIEHL":
                self.trace = f'''
                    current_learning_rate : 1
                    w : 1
                    post2before                                         : 1
                    dpre/dt   =   -pre/({self.pre_tau}*ms)              : 1 (event-driven)
                    dpost1/dt  = -post1/({self.post_tau}*ms)            : 1 (event-driven)
                    dpost2/dt  = -post2/({self.post_tau + 20}*ms)       : 1 (event-driven)
                '''
                self.pre_synapse = f'''
                    pre = 1. 
                    w = clip(w - current_learning_rate*post1, 0, {self.w_max})
                '''
                self.post_synapse_exc = f'''
                    post2before = post2
                    w = clip(w + (current_learning_rate/100) * pre * post2before, 0, {self.w_max})
                    post1 = 1.
                    post2 = 1.
                '''
            else:
                raise ValueError(f"{STDP} is not an allowed STDP type.")

        # Defining layers
        self.competition_layer = NeuronGroup(
            N=self.competition_dim,
            model=self.competition_dynamics,
            method="euler",
            threshold="V >= threshold",
            reset=self.competition_threshold_adaptive_reset,
            refractory=f"{self.excitatory_refractory}*ms",
        )
        self.competition_layer.V = f"{self.excitatory_rest} * mV"
        self.competition_layer.threshold = f"{self.excitatory_threshold} * mV"
        self.competition_layer.gE = 0
        self.competition_layer.gI = 0
        self.competition_spikes = SpikeMonitor(
            source=self.competition_layer,
            record=self.record_competition_spikes,
        )

        # Defining synapses
        self.liquid_exc_to_competition_synapse = Synapses(
            source = self.liquid_layer_exc,
            target = self.competition_layer,
            model = self.trace,
            on_pre = self.pre_synapse,
            on_post = self.post_synapse_exc,
            method = "euler",
        )
        self.liquid_exc_to_competition_synapse.connect(
            p = self.excitatory_competition_prob,
        )
        self.liquid_exc_to_competition_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_competition_synapse.current_learning_rate = self.normal_learning_rate
        self.competition_to_competition_synapse = Synapses(
            source=self.competition_layer,
            target=self.competition_layer,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.competition_to_competition_synapse.connect(condition="i!=j")
        self.competition_to_competition_synapse.w = self.w_inhibition
        
        # Adding to network
        self.network.add(
            self.competition_layer,
            self.competition_to_competition_synapse,
            self.competition_spikes,
            self.liquid_exc_to_competition_synapse,
        )
        
        self.network.store("Initialized")

    def reset_network_spike_counts(self) -> None:
        self.network.remove(
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
            self.competition_spikes,
        )
        del self.input_spikes
        del self.liquid_spikes_exc
        del self.liquid_spikes_inh
        del self.competition_spikes
        self.input_spikes = SpikeMonitor(
            source=self.input_layer,
            record=self.record_input_spikes,
        )
        self.liquid_spikes_exc = SpikeMonitor(
            source=self.liquid_layer_exc,
            record=self.record_liquid_spikes_exc,
        )
        self.liquid_spikes_inh = SpikeMonitor(
            source=self.liquid_layer_inh,
            record=self.record_liquid_spikes_inh,
        )
        self.competition_spikes = SpikeMonitor(
            source=self.competition_layer,
            record=self.record_competition_spikes,
        )
        self.network.add(
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
            self.competition_spikes,
        )

    def set_train_state(self) -> None:
        self.reset_network_spike_counts()
        self.competition_threshold_delta = self.std_comp_thresh_del
        self.liquid_exc_to_competition_synapse.current_learning_rate = self.normal_learning_rate

    def set_test_state(self) -> None:
        self.reset_network_spike_counts()
        self.competition_threshold_delta = 0 
        self.competition_layer.threshold = self.excitatory_threshold *mV
        self.liquid_exc_to_competition_synapse.current_learning_rate = 0

    def run(
        self,
        image: torch.tensor,
        reset: bool = False,
        run_time: int = None,
        extra_time: int = None,
        add_rate: float = 0.,
    ) -> None:
        # Flattening image
        flattened_image = np.array(image.flatten())
        # Making poission input neurons fire proportional to pixel strength
        self.input_layer.rates = (add_rate + self.rate_conversion * flattened_image) * Hz
        # Resetting membrane potentinals
        if reset == True:
            self.liquid_layer_exc.V = f"{self.excitatory_rest}*mV"
            self.liquid_layer_exc.gE = 0
            self.liquid_layer_exc.gI = 0
            self.liquid_layer_inh.V = f"{self.inhibitory_rest}*mV"
            self.liquid_layer_inh.gE = 0
            self.liquid_layer_inh.gI = 0
            self.competition_layer.V = f"{self.excitatory_rest}*mV"
            self.competition_layer.gE = 0
            self.competition_layer.gI = 0
        # Running network for time_to_recognize miliseconds
        if run_time is not None:
            time_of_simulation = run_time
        else:
            time_of_simulation = self.time_to_recognize
        self.network.run(duration = time_of_simulation * ms)
        # Run an extra extra_time ms
        if extra_time is not None:
            more_time = extra_time
        else:
            more_time = self.extra_time
        self.input_layer.rates = 0 * flattened_image * Hz
        self.network.run(duration = more_time * ms)

    def training(self, images, reset_params: bool = False, reset_spikes: bool = True) -> None:
        self.set_train_state()
        # training for set of images
        for image in tqdm(images, total=len(images)):
            if reset_spikes == True:
                self.reset_network_spike_counts()
            self.run(
                image=image, reset=reset_params
            )
            its = 1
            while sum(self.competition_spikes.count[:]) < 5:
                self.run(image = image, reset = False, run_time = 350, extra_time = 0, add_rate = 32*its)
                its += 1 
                if its > 10:
                    break

    def assign_classes(
        self,
        images,
        image_labels: list,
        to_be_assigned_classes: list,
        classes: list,
    ) -> list:
        self.set_test_state()
        max_spike_mat = np.zeros(shape = (len(to_be_assigned_classes), len(classes)))
        for i, image in tqdm(enumerate(images), total=len(images)):
            self.reset_network_spike_counts()
            self.run(
                image=image, reset=True
            )
            its = 1
            while sum(self.competition_spikes.count[:]) < 3:
                self.run(image = image, reset = False, run_time = 350, extra_time = 0, add_rate = 32*its) 
                its += 1
                if its > 10:
                    break
            max_firing_rate_idx = np.argmax(self.competition_spikes.count[:])
            try:
                max_spike_mat[max_firing_rate_idx, image_labels[i]] += 1
            except Exception:
                pass
        for j in range(len(to_be_assigned_classes)):
            to_be_assigned_classes[j] = np.argmax(max_spike_mat[j,:])
        return to_be_assigned_classes

    def testing(
        self,
        images,
        image_labels: list,
        assigned_classes: list,
        classes: list,
    ) -> tuple:
        # running with frozen learning parameters
        self.set_test_state()
        accuracy_count = 0
        mislabels = []
        confusion_mat = np.zeros(shape = (len(classes), len(classes))) # rows = actual, columns = label
        ranks = rank(image_labels)
        max_relative_firing_rates = np.empty(shape = (len(images), 3))
        for i, image in tqdm(enumerate(images), total=len(images)):
            self.reset_network_spike_counts()
            avg_firing_rates_per_class = np.zeros(len(classes))
            self.run(
                image=image, reset=True
            )
            its = 1
            while sum(self.competition_spikes.count[:]) < 3:
                self.run(image = image, reset = False, run_time = 350, extra_time = 0, add_rate = 32*its) 
                its += 1
                if its > 10:
                    break
            for j in range(len(classes)):
                idxs = [k for k, l in enumerate(assigned_classes) if l == classes[j]]
                if len(idxs) != 0:
                    avg_firing_rates_per_class[j] = np.mean([self.competition_spikes.count[k] for k in idxs])
            max_firing_rate_label = np.argmax(avg_firing_rates_per_class)
            if max_firing_rate_label > 9:
                raise ValueError(f"avg_firing_rates_per_class: {avg_firing_rates_per_class}\nmax_firing_rate_label: {max_firing_rate_label}")
            max_firing_rate_local_label = np.argmax(avg_firing_rates_per_class)
            max_firing_rate_class_label = classes[max_firing_rate_local_label]
            max_relative_firing_rates[i][0] = avg_firing_rates_per_class[max_firing_rate_local_label]/sum(avg_firing_rates_per_class)
            max_relative_firing_rates[i][1] = max_firing_rate_class_label
            max_relative_firing_rates[i][2] = image_labels[i]
            if max_firing_rate_label == image_labels[i]:
                accuracy_count += 1
                confusion_mat[ranks[i],ranks[i]] += 1
            else:
                mislabels += [(max_firing_rate_label, image_labels[i])]
                confusion_mat[max_firing_rate_label, ranks[i]] += 1
        return accuracy_count/len(images), confusion_mat/len(images), max_relative_firing_rates, mislabels

    def dim_reduction(
        self, images: list, num_classes: int = 10, num_samples_per_class: int = 100, algorithm: str = "PCA", num_components: int = 2,
    ) -> tuple:
        # reducing dimensionality of input and liquid layer for visualization purposes, each image results in one data point
        if algorithm == "PCA":
            transform = PCA(n_components = num_components, random_state = 42)
        elif algorithm == "MDS":
            transform = MDS(n_components = num_components, random_state = 42)
        elif algorithm == "UMAP":
            transform = UMAP(n_components = num_components, random_state = 42)
        else:
            raise ValueError(f"{algorithm} is not a valid algorithm.")
        self.set_test_state()
        X_liquid = np.empty(shape = (len(images), int(self.liquid_dim*self.excitatory_inhibitory_ratio))) # liquid_dim number of dimensions for each data point
        X_inputs = np.empty(shape = (len(images), self.input_dim)) # input_dim number of dimensions for each data point
        for j in range(num_classes):
            for i, image in tqdm(enumerate(images[j*(num_samples_per_class):(j+1)*(num_samples_per_class)]), total=len(images[j*(num_samples_per_class):(j+1)*(num_samples_per_class)])):
                self.reset_network_spike_counts()
                self.run(image = image, reset = True)
                X_inputs[j*num_samples_per_class+i,:] = self.input_spikes.count[:]
                X_liquid[j*num_samples_per_class+i,:] = self.liquid_spikes_exc.count[:]
        try:
            X_inputs_transformed = transform.fit_transform(X_inputs)
            X_liquid_transformed = transform.fit_transform(X_liquid)
        except:
            raise ValueError("Not enough spiking is occuring in one of the layers.")
        return X_inputs_transformed, X_liquid_transformed
    
class NMNIST_network:
    def __init__(
        self,

        input_dim: int = 34 * 34,
        liquid_dim: int = 1000,
        competition_dim: int = 400,

        record_input_spikes: bool = False,
        record_liquid_spikes_exc: bool = False,
        record_liquid_spikes_inh: bool = False,
        record_competition_spikes: bool = False,

        input_excitatory_prob: float = 0.2,
        input_inhibitory_prob: float = 0.0,
        excitatory_inhibitory_ratio: float = 0.8,
        excitatory_excitatory_prob: float = 0.4,
        excitatory_inhibitory_prob: float = 0.4,
        inhibitory_excitatory_prob: float = 0.5,
        inhibitory_inhibitory_prob: float = 0.0,
        excitatory_competition_prob: float = 1,
        inhibitory_competition_prob: float = 0.0,

        excitatory_threshold: float = -52,
        excitatory_reset: float = -65,
        excitatory_rest: float = -65,
        excitatory_equilibrium_potential: float = 0,
        excitatory_gt: float = 1,
        excitatory_tau: float = 100,
        excitatory_refractory: float = 5,
        
        inhibitory_threshold: float = -40,
        inhibitory_reset: float = -45,
        inhibitory_rest: float = -60,
        inhibitory_equlibrium_potential_e: float = -100,
        inhibitory_equilibrium_potential_i: float = -85,
        inhibitory_gt: float = 2,
        inhibitory_tau: float = 10,
        inhibitory_refractory: float = 2,
        
        competition_threshold_delta: float = 0.05,
        competition_threshold_tau: float = 1000,

        normal_learning_rate: float = 0.05,
        w_max: float = 1,
        w_inhibition: float = 1,
        pre_tau: float = 20,
        post_tau: float = 20,
        pre_target: float = 0.4,
        STDP_dependence_mu: float = 1,
        STDP_dependence_beta: float = 0.2,
        time_to_recognize: int = 350,
        extra_time: int = 150,
        rate_conversion: float = 1,
    
    ) -> None:
        self.input_dim = input_dim
        self.liquid_dim = liquid_dim
        self.competition_dim = competition_dim

        self.record_input_spikes = record_input_spikes
        self.record_liquid_spikes_exc = record_liquid_spikes_exc
        self.record_liquid_spikes_inh = record_liquid_spikes_inh
        self.record_competition_spikes = record_competition_spikes

        self.input_excitatory_prob = input_excitatory_prob
        self.input_inhibitory_prob = input_inhibitory_prob
        self.excitatory_inhibitory_ratio = excitatory_inhibitory_ratio
        self.excitatory_excitatory_prob = excitatory_excitatory_prob
        self.excitatory_inhibitory_prob = excitatory_inhibitory_prob
        self.inhibitory_excitatory_prob = inhibitory_excitatory_prob
        self.inhibitory_inhibitory_prob = inhibitory_inhibitory_prob
        self.excitatory_competition_prob = excitatory_competition_prob
        self.inhibitory_competition_prob = inhibitory_competition_prob

        self.excitatory_threshold = excitatory_threshold
        self.excitatory_reset = excitatory_reset
        self.excitatory_rest = excitatory_rest
        self.excitatory_equilibrium_potential = excitatory_equilibrium_potential
        self.excitatory_gt = excitatory_gt
        self.excitatory_tau = excitatory_tau
        self.excitatory_refractory = excitatory_refractory
        self.inhibitory_threshold = inhibitory_threshold
        self.inhibitory_reset = inhibitory_reset
        self.inhibitory_rest = inhibitory_rest
        self.inhibitory_equilibrium_potential_e = inhibitory_equlibrium_potential_e
        self.inhibitory_equilibrium_potential_i = inhibitory_equilibrium_potential_i
        self.inhibitory_gt = inhibitory_gt
        self.inhibitory_tau = inhibitory_tau
        self.inhibitory_refractory = inhibitory_refractory

        self.competition_threshold_delta = competition_threshold_delta
        self.std_comp_thresh_del = self.competition_threshold_delta
        self.competition_threshold_tau = competition_threshold_tau

        self.normal_learning_rate = normal_learning_rate
        self.w_max = w_max
        self.w_inhibition = w_inhibition
        self.pre_tau = pre_tau
        self.post_tau = post_tau
        self.pre_target = pre_target
        self.STDP_dependence_mu = STDP_dependence_mu
        self.STDP_dependence_beta = STDP_dependence_beta
        self.time_to_recognize = time_to_recognize
        self.extra_time = extra_time
        self.rate_conversion = rate_conversion

        # Defining network
        self.network = Network()
        seed(seed = 42)

    def initialize_network(
        self,
        STDP: str = "one_sided_stdDIEHL",
        variable_learning_rate: bool = True,
    ) -> None:

        # INPUT TO LIQUID INITIALIZATION

        # Defining dynamics
        self.excitatory_dynamics = f"""
            dV/dt = (({self.excitatory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_e} * mV - V))/({self.excitatory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
        """
        self.inhibitory_dynamics = f"""
            dV/dt = (({self.inhibitory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_i} * mV - V))/({self.inhibitory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
        """
        self.static_weights = f"""
            w : 1
        """
        self.excitatory_weights_integration = f"""
            gE_post += w 
        """
        self.inhibitory_weights_integration = f"""
            gI_post += w 
        """

        # Defining layers
        self.input_layer = SpikeGeneratorGroup(
            N=self.input_dim,
            indices=[],
            times=[]*ms,
        )
        self.input_spikes = SpikeMonitor(
            source = self.input_layer,
            record = self.record_input_spikes,
        )
        self.liquid_layer_exc = NeuronGroup(
            N=int(self.liquid_dim * self.excitatory_inhibitory_ratio),
            model=self.excitatory_dynamics,
            method="euler",
            threshold=f"V >= {self.excitatory_threshold}*mV",
            reset=f"V = {self.excitatory_reset}*mV",
            refractory=f"{self.excitatory_refractory}*ms",
        )
        self.liquid_layer_exc.V = (self.excitatory_rest) * mV
        self.liquid_layer_exc.gE = 0
        self.liquid_layer_exc.gI = 0
        self.liquid_layer_inh = NeuronGroup(
            N=self.liquid_dim - int(self.liquid_dim * self.excitatory_inhibitory_ratio),
            model=self.inhibitory_dynamics,
            method="euler",
            threshold=f"V >= {self.inhibitory_threshold}*mV",
            reset=f"V = {self.inhibitory_reset}*mV",
            refractory=f"{self.inhibitory_refractory}*ms",
        )
        self.liquid_layer_inh.V = (self.inhibitory_rest) * mV
        self.liquid_layer_inh.gE = 0
        self.liquid_layer_inh.gI = 0
        self.liquid_spikes_exc = SpikeMonitor(
            source=self.liquid_layer_exc,
            record=self.record_liquid_spikes_exc,
        )
        self.liquid_spikes_inh = SpikeMonitor(
            source=self.liquid_layer_inh,
            record=self.record_liquid_spikes_inh,
        )

        # Defining synapses
        self.input_to_liquid_exc_synapse = Synapses(
            source=self.input_layer,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.input_to_liquid_exc_synapse.connect(p = self.input_excitatory_prob)
        self.input_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.input_to_liquid_inh_synapse = Synapses(
            source=self.input_layer,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.input_to_liquid_inh_synapse.connect(p = self.input_inhibitory_prob)
        self.input_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_liquid_exc_synapse = Synapses(
            source=self.liquid_layer_exc,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.liquid_exc_to_liquid_exc_synapse.connect(
            condition="i!=j",
            p=self.excitatory_excitatory_prob,
        )
        self.liquid_exc_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_liquid_inh_synapse = Synapses(
            source=self.liquid_layer_exc,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.excitatory_weights_integration,
            method="euler",
        )
        self.liquid_exc_to_liquid_inh_synapse.connect(
            p=self.excitatory_inhibitory_prob,
        )
        self.liquid_exc_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"
        self.liquid_inh_to_liquid_exc_synapse = Synapses(
            source=self.liquid_layer_inh,
            target=self.liquid_layer_exc,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.liquid_inh_to_liquid_exc_synapse.connect(
            p=self.inhibitory_excitatory_prob,
        )
        self.liquid_inh_to_liquid_exc_synapse.w = f"rand()*{self.w_max}"
        self.liquid_inh_to_liquid_inh_synapse = Synapses(
            source=self.liquid_layer_inh,
            target=self.liquid_layer_inh,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.liquid_inh_to_liquid_inh_synapse.connect(
            condition="i!=j",
            p=self.inhibitory_inhibitory_prob,
        )
        self.liquid_inh_to_liquid_inh_synapse.w = f"rand()*{self.w_max}"

        # Adding to network
        self.network.add(
            self.input_layer,
            self.liquid_layer_exc,
            self.liquid_layer_inh,
            self.input_to_liquid_exc_synapse,
            self.input_to_liquid_inh_synapse,
            self.liquid_exc_to_liquid_exc_synapse,
            self.liquid_exc_to_liquid_inh_synapse,
            self.liquid_inh_to_liquid_exc_synapse,
            self.liquid_inh_to_liquid_inh_synapse,
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
        )

        # LIQUID TO COMPETITION INITIALIZATION

        # Defining competition neuron dynamics
        self.competition_dynamics = f"""
            dV/dt = (({self.excitatory_rest} * mV - V) + gE*({self.excitatory_equilibrium_potential} * mV - V) + gI*({self.inhibitory_equilibrium_potential_e} * mV - V))/({self.excitatory_tau}*ms) : volt
            dgE/dt = -gE/({self.excitatory_gt}*ms) : 1
            dgI/dt = -gI/({self.inhibitory_gt}*ms) : 1
            dthreshold/dt = -(threshold - {self.excitatory_threshold}*mV)/({self.competition_threshold_tau}*ms) : volt
        """
        self.competition_threshold_adaptive_reset = f"""
            V = {self.excitatory_reset}*mV
            threshold += {self.competition_threshold_delta}*mV
        """
        
        # Defining STDP dynamics
        if variable_learning_rate == True:
            if STDP == "one_sided_CFN":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w 
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + (current_learning_rate/(post + 1))*(pre/({self.pre_tau}) - w), 0, {self.w_max})
                """
            elif STDP == "one_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + (current_learning_rate/(post + 1))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "one_sided_expDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100)/(post + 1))*(pre*exp(-{self.STDP_dependence_beta})-{self.pre_target}*exp(-{self.STDP_dependence_beta}*({self.w_max}-w))), 0, {self.w_max})
                """
            elif STDP == "two_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                    w = clip(w - current_learning_rate*post*w**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100)/(post + 1))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            else:
                raise ValueError(f"{STDP} is not an allowed STDP type.")
        else:
            if STDP == "one_sided_CFN":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w 
                """
                self.post_synapse_exc = f"""
                    w = clip(w + (current_learning_rate)*(pre/({self.pre_tau}) - w), 0, {self.w_max})
                """
            elif STDP == "one_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    w = clip(w + (current_learning_rate)*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "one_sided_expDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                """
                self.post_synapse_exc = f"""
                    w = clip(w + ((current_learning_rate/100))*(pre*exp(-{self.STDP_dependence_beta})-{self.pre_target}*exp(-{self.STDP_dependence_beta}*({self.w_max}-w))), 0, {self.w_max})
                """
            elif STDP == "two_sided_stdDIEHL":
                self.trace = f"""
                    current_learning_rate                 : 1
                    w                                     : 1
                    dpre/dt = -pre/({self.pre_tau}*ms)    : 1 (event-driven)
                    dpost/dt = -post/({self.post_tau}*ms)  : 1 (event-driven)
                """
                self.pre_synapse = f"""
                    pre += 1
                    gE_post += w
                    w = clip(w - current_learning_rate*post*w**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
                self.post_synapse_exc = f"""
                    post += 1
                    w = clip(w + ((current_learning_rate/100))*(pre - {self.pre_target})*({self.w_max} - w)**{self.STDP_dependence_mu}, 0, {self.w_max})
                """
            elif STDP == "test_DIEHL":
                self.trace = f'''
                    current_learning_rate : 1
                    w : 1
                    post2before                                         : 1
                    dpre/dt   =   -pre/({self.pre_tau}*ms)              : 1 (event-driven)
                    dpost1/dt  = -post1/({self.post_tau}*ms)            : 1 (event-driven)
                    dpost2/dt  = -post2/({self.post_tau + 20}*ms)       : 1 (event-driven)
                '''
                self.pre_synapse = f'''
                    pre = 1. 
                    w = clip(w - current_learning_rate*post1, 0, {self.w_max})
                '''
                self.post_synapse_exc = f'''
                    post2before = post2
                    w = clip(w + (current_learning_rate/100) * pre * post2before, 0, {self.w_max})
                    post1 = 1.
                    post2 = 1.
                '''
            else:
                raise ValueError(f"{STDP} is not an allowed STDP type.")

        # Defining layers
        self.competition_layer = NeuronGroup(
            N=self.competition_dim,
            model=self.competition_dynamics,
            method="euler",
            threshold="V >= threshold",
            reset=self.competition_threshold_adaptive_reset,
            refractory=f"{self.excitatory_refractory}*ms",
        )
        self.competition_layer.V = f"{self.excitatory_rest} * mV"
        self.competition_layer.threshold = f"{self.excitatory_threshold} * mV"
        self.competition_layer.gE = 0
        self.competition_layer.gI = 0
        self.competition_spikes = SpikeMonitor(
            source=self.competition_layer,
            record=self.record_competition_spikes,
        )

        # Defining synapses
        self.liquid_exc_to_competition_synapse = Synapses(
            source = self.liquid_layer_exc,
            target = self.competition_layer,
            model = self.trace,
            on_pre = self.pre_synapse,
            on_post = self.post_synapse_exc,
            method = "euler",
        )
        self.liquid_exc_to_competition_synapse.connect(
            p = self.excitatory_competition_prob,
        )
        self.liquid_exc_to_competition_synapse.w = f"rand()*{self.w_max}"
        self.liquid_exc_to_competition_synapse.current_learning_rate = self.normal_learning_rate
        self.competition_to_competition_synapse = Synapses(
            source=self.competition_layer,
            target=self.competition_layer,
            model=self.static_weights,
            on_pre=self.inhibitory_weights_integration,
            method="euler",
        )
        self.competition_to_competition_synapse.connect(condition="i!=j")
        self.competition_to_competition_synapse.w = self.w_inhibition
        
        # Adding to network
        self.network.add(
            self.competition_layer,
            self.competition_to_competition_synapse,
            self.competition_spikes,
            self.liquid_exc_to_competition_synapse,
        )
        
        self.network.store("Initialized")

    def reset_network_spike_counts(self) -> None:
        self.network.remove(
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
            self.competition_spikes,
        )
        del self.input_spikes
        del self.liquid_spikes_exc
        del self.liquid_spikes_inh
        del self.competition_spikes
        self.input_spikes = SpikeMonitor(
            source=self.input_layer,
            record=self.record_input_spikes,
        )
        self.liquid_spikes_exc = SpikeMonitor(
            source=self.liquid_layer_exc,
            record=self.record_liquid_spikes_exc,
        )
        self.liquid_spikes_inh = SpikeMonitor(
            source=self.liquid_layer_inh,
            record=self.record_liquid_spikes_inh,
        )
        self.competition_spikes = SpikeMonitor(
            source=self.competition_layer,
            record=self.record_competition_spikes,
        )
        self.network.add(
            self.input_spikes,
            self.liquid_spikes_exc,
            self.liquid_spikes_inh,
            self.competition_spikes,
        )

    def set_train_state(self) -> None:
        self.reset_network_spike_counts()
        self.liquid_exc_to_competition_synapse.current_learning_rate = self.normal_learning_rate
        self.competition_threshold_delta = self.std_comp_thresh_del

    def set_test_state(self) -> None:
        self.reset_network_spike_counts()
        self.competition_threshold_delta = 0 
        self.competition_layer.threshold = self.excitatory_threshold * mV
        self.liquid_exc_to_competition_synapse.current_learning_rate = 0

    def run(
        self,
        saccades_events: list,
        saccades_times: list,
        reset: bool = False,
        run_time: int = None,
        extra_time: float = None,
        extra_time_saccades: float = None,
    ) -> None:
        if extra_time_saccades is not None:
            more_time_saccades = extra_time_saccades
        else:
            more_time_saccades = 0
        time_vec = [i + more_time_saccades for i in saccades_times]
        self.input_layer.set_spikes(indices = saccades_events, times = time_vec*ms)
        # Resetting membrane potentinals
        if reset == True:
            self.liquid_layer_exc.V = f"{self.excitatory_rest}*mV"
            self.liquid_layer_exc.gE = 0
            self.liquid_layer_exc.gI = 0
            self.liquid_layer_inh.V = f"{self.inhibitory_rest}*mV"
            self.liquid_layer_inh.gE = 0
            self.liquid_layer_inh.gI = 0
        # Running network for time_to_recognize miliseconds
        if run_time is not None:
            time_of_simulation = run_time
        else:
            time_of_simulation = self.time_to_recognize
        self.network.run(duration = time_of_simulation * ms)
        # Run an extra extra_time ms
        if extra_time is not None:
            more_time = extra_time
        else:
            more_time = self.extra_time
        self.input_layer.set_spikes(
            indices = [],
            times = []*ms,
        )
        self.network.run(duration = more_time * ms)

    def training(self, saccades_events: list, saccades_times: list, reset_dynamic_params: bool = False, reset_spikes: bool = True) -> None:
        self.set_train_state()
        # training for set of images
        for i in tqdm(range(len(saccades_events)), total=len(saccades_events)):
            if reset_spikes == True:
                self.reset_network_spike_counts()
            self.run(
                saccades_events = saccades_events[i],
                saccades_times = saccades_times[i],
                reset=reset_dynamic_params, extra_time_saccades = self.network.t/ms,
            )
            its = 1
            while (sum(self.competition_spikes.count[:]) < 5):
                self.run(saccades_events = saccades_events[i], saccades_times = saccades_times[i], reset = False, run_time = self.time_to_recognize, extra_time = 0, extra_time_saccades = self.network.t/ms)
                its += 1 
                if its > 10:
                    break

    def assign_classes(
        self,
        saccades_events: list,
        saccades_times: list,
        saccades_labels: list,
        to_be_assigned_classes: list,
        classes: list,
    ) -> list:
        self.set_test_state()
        max_spike_mat = np.zeros(shape = (len(to_be_assigned_classes), len(classes)))
        for i in tqdm(range(len(saccades_events)), total=len(saccades_events)):
            self.reset_network_spike_counts()
            self.run(
                saccades_events = saccades_events[i], saccades_times = saccades_times[i], reset=True, extra_time_saccades = self.network.t/ms,
            )
            its = 1
            while (sum(self.competition_spikes.count[:]) < 3):
                self.run(saccades_events = saccades_events[i], saccades_times = saccades_times[i], reset = False, run_time = 350, extra_time = 0, extra_time_saccades = self.network.t/ms) 
                its += 1
                if its > 10:
                    break
            max_firing_rate_idx = np.argmax(self.competition_spikes.count[:])
            try:
                max_spike_mat[max_firing_rate_idx, saccades_labels[i]] += 1
            except Exception:
                pass
        for j in range(len(to_be_assigned_classes)):
            to_be_assigned_classes[j] = np.argmax(max_spike_mat[j,:])
        return to_be_assigned_classes

    def testing(
        self,
        saccades_events: list,
        saccades_times: list,
        saccades_labels: list,
        assigned_classes: list,
        classes: list,
    ) -> tuple:
        # running with frozen learning parameters
        self.set_test_state()
        accuracy_count = 0
        mislabels = []
        confusion_mat = np.zeros(shape = (len(classes), len(classes))) # rows = actual, columns = label
        ranks = rank(saccades_labels)
        max_relative_firing_rates = np.empty(shape = (len(saccades_events), 3))
        for i in tqdm(range(len(saccades_events)), total=len(saccades_events)):
            self.reset_network_spike_counts()
            avg_firing_rates_per_class = np.zeros(len(classes))
            self.run(
                saccades_events = saccades_events[i], saccades_times = saccades_times[i], reset=True, extra_time_saccades = self.network.t/ms,
            )
            its = 1
            while (sum(self.competition_spikes.count[:]) < 3):
                self.run(saccades_events = saccades_events[i], saccades_times = saccades_times[i], reset = False, run_time = 350, extra_time = 0, extra_time_saccades = self.network.t/ms) 
                its += 1
                if its > 10:
                    break
            for j in range(len(classes)):
                idxs = [k for k, l in enumerate(assigned_classes) if l == classes[j]]
                if len(idxs) != 0:
                    avg_firing_rates_per_class[j] = np.mean([self.competition_spikes.count[k] for k in idxs])
            max_firing_rate_local_label = np.argmax(avg_firing_rates_per_class)
            max_firing_rate_class_label = classes[max_firing_rate_local_label]
            max_relative_firing_rates[i][0] = avg_firing_rates_per_class[max_firing_rate_local_label]/sum(avg_firing_rates_per_class)
            max_relative_firing_rates[i][1] = max_firing_rate_class_label
            max_relative_firing_rates[i][2] = saccades_labels[i]
            if max_firing_rate_class_label == saccades_labels[i]:
                accuracy_count += 1
                confusion_mat[ranks[i],ranks[i]] += 1
            else:
                mislabels += [(max_firing_rate_class_label, saccades_labels[i])]
                confusion_mat[max_firing_rate_local_label, ranks[i]] += 1
        return accuracy_count/len(saccades_events), confusion_mat/len(saccades_events), max_relative_firing_rates, mislabels
    
    def dim_reduction(
        self, saccades_events: list, saccades_times: list, num_classes: int = 10, num_samples_per_class: int = 100, algorithm: str = "PCA", num_components: int = 2,
    ) -> tuple:
        # reducing dimensionality of input and liquid layer for visualization purposes, each image results in one data point
        if algorithm == "PCA":
            transform = PCA(n_components = num_components, random_state = 42)
        elif algorithm == "MDS":
            transform = MDS(n_components = num_components, random_state = 42)
        elif algorithm == "UMAP":
            transform = UMAP(n_components = num_components, random_state = 42)
        else:
            raise ValueError(f"{algorithm} is not a valid algorithm.")
        self.set_test_state()
        X_liquid = np.empty(shape = (len(saccades_events), int(self.liquid_dim*self.excitatory_inhibitory_ratio))) # liquid_dim number of dimensions for each data point
        X_inputs = np.empty(shape = (len(saccades_events), self.input_dim)) # input_dim number of dimensions for each data point
        for j in range(num_classes):
            for i, (saccades_e, saccades_t) in tqdm(enumerate(zip(saccades_events[j*(num_samples_per_class):(j+1)*(num_samples_per_class)], saccades_times[j*(num_samples_per_class):(j+1)*(num_samples_per_class)])), total=len(saccades_events[j*(num_samples_per_class):(j+1)*(num_samples_per_class)])):
                self.reset_network_spike_counts()
                self.run(saccades_events = saccades_e, saccades_times = saccades_t, reset = True, extra_time_saccades = self.network.t/ms)
                X_inputs[j*num_samples_per_class+i,:] = self.input_spikes.count[:]
                X_liquid[j*num_samples_per_class+i,:] = self.liquid_spikes_exc.count[:]
        try:
            X_inputs_transformed = transform.fit_transform(X_inputs)
            X_liquid_transformed = transform.fit_transform(X_liquid)
        except:
            raise ValueError("Not enough spiking is occuring in one of the layers.")
        return X_inputs_transformed, X_liquid_transformed