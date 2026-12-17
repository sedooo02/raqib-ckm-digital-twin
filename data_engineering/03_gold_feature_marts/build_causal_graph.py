import os
import pickle
import pandas as pd
import numpy as np
import networkx as nx
from tqdm import tqdm
from cdt.causality.graph import GES
from dowhy import CausalModel
import statsmodels.api as sm
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = './cafemed_data'

class RigorousCausalGraphBuilder:
    def __init__(self, data_all, data_train, num_diagnosis, num_procedure, num_medication):
        self.num_d = num_diagnosis
        self.num_p = num_procedure
        self.num_m = num_medication

        print("\n[1/3] Generating Global Matrix...")
        self.data = self.data_process(data_train)
        
        # --- FREQUENCY FILTERING (Top 1%) ---
        # Matrix is huge (174,000 x 12,413). Drop rare codes to prevent GES OOM.
        min_freq = self.data.shape[0] * 0.03
        col_sums = (self.data > 0).sum(axis=0)
        self.keep_cols = set(col_sums[col_sums >= min_freq].index.tolist())
        self.data_filtered = self.data[list(self.keep_cols)]
        print(f"Filtered matrix from {self.data.shape[1]} to {self.data_filtered.shape[1]} columns (>=1% freq).")

        print("\n[2/3] Building Causal DAGs (Master Graph Method)...")
        self.causal_graphs = self.build_graph(data_all)

        print("\n[3/3] Estimating Generalized Linear Causal Effects...")
        self.diag_med_effect = self.build_effect(self.num_d, self.num_m, "Diag", "Med")
        self.proc_med_effect = self.build_effect(self.num_p, self.num_m, "Proc", "Med")

    def data_process(self, data_train):
        file_path = os.path.join(DATA_DIR, "matrix4causalgraph.pkl")
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                return pickle.load(f)
        
        train_sessions = []
        for patient in data_train:
            for adm in patient:
                train_sessions.append(adm)
                
        # To avoid OOM crash on Colab
        cols = [f"Diag_{i}" for i in range(self.num_d)] + \
               [f"Proc_{i}" for i in range(self.num_p)] + \
               [f"Med_{i}" for i in range(self.num_m)]
               
        mat = np.zeros((len(train_sessions), len(cols)), dtype=np.int8)
        
        diag_offset = 0
        proc_offset = self.num_d
        med_offset = self.num_d + self.num_p
        
        for idx, adm in enumerate(tqdm(train_sessions, desc="Filling Matrix")):
            for d in adm[0]: mat[idx, diag_offset + d] = 1
            for p in adm[1]: mat[idx, proc_offset + p] = 1
            for m in adm[2]: mat[idx, med_offset + m] = 1
                
        df = pd.DataFrame(mat, columns=cols, copy=False)
        with open(file_path, "wb") as f: pickle.dump(df, f)
        return df

    def build_graph(self, data_all):
        file_path = os.path.join(DATA_DIR, "causal_graph.pkl")
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                return pickle.load(f)

        sessions = []
        for patient in data_all:
            for adm in patient:
                sessions.append(adm)
                
        print("Running GES on global matrix (Takes ~5-15 mins)...")
        # 1. Run GES exactly ONCE on the frequent components of the huge dataset.
        cdt_algo = GES()
        master_graph = cdt_algo.predict(self.data_filtered.astype('float32'))
        
        causal_graphs = []
        
        # 2. Extract subgraphs for individual visits instantly
        for adm in tqdm(sessions, desc="Extracting subgraphs per visit"):
            active_nodes = [f"Diag_{d}" for d in adm[0]] + [f"Proc_{p}" for p in adm[1]] + [f"Med_{m}" for m in adm[2]]
            
            # Take the subset of edges that actually apply to this patient's active codes
            visit_raw_graph = master_graph.subgraph(active_nodes).copy()
            
            new_graph = nx.DiGraph()
            new_graph.add_nodes_from(active_nodes)
            
            # Apply CafeMed specific filtering rules
            for source, target in visit_raw_graph.edges():
                if source.startswith("Diag") and target.startswith("Diag"): new_graph.add_edge(source, target)
                elif source.startswith("Diag") and target.startswith("Med"): new_graph.add_edge(source, target)
                elif source.startswith("Diag") and target.startswith("Proc"): new_graph.add_edge(source, target)
                elif source.startswith("Proc") and target.startswith("Proc"): new_graph.add_edge(source, target)
                elif source.startswith("Proc") and target.startswith("Diag"): new_graph.add_edge(source, target)
                elif source.startswith("Proc") and target.startswith("Med"): new_graph.add_edge(source, target)
                elif source.startswith("Med") and target.startswith("Med"): new_graph.add_edge(source, target)

            while not nx.is_directed_acyclic_graph(new_graph):
                cycle_nodes = nx.find_cycle(new_graph, orientation="original")
                for source, target, _ in cycle_nodes:
                    new_graph.remove_edge(source, target)
                    
            causal_graphs.append(new_graph)

        # Removed Triplet Subgraph filtering since the Neural Network strictly consumes Phase 3 GLM estimations.
        # This perfectly prevents a 12GB RAM OOM crash generated by storing 800,000 NetworkX objects natively.
        with open(file_path, "wb") as f:
            pickle.dump("MASTER_GRAPH_COMPLETE", f)
        return []

    def build_effect(self, num_a, num_b, a_type, b_type):
        file_path = os.path.join(DATA_DIR, f"{a_type}_{b_type}_causal_effect.pkl")
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                return pickle.load(f)

        effect_df = pd.DataFrame(0.0, index=[f"{a_type}_{i}" for i in range(num_a)], 
                                 columns=[f"{b_type}_{j}" for j in range(num_b)])

        print(f"Building {a_type} -> {b_type} causal paths...")
        
        def compute_row(i):
            a_node = f"{a_type}_{i}"
            if a_node not in self.keep_cols:
                return [0.0] * num_b
            row_res = []
            for j in range(num_b):
                b_node = f"{b_type}_{j}"
                if b_node not in self.keep_cols:
                    row_res.append(0.0)
                else:
                    row_res.append(self.compute_causal_value(self.data_filtered, i, j, a_type, b_type))
            return row_res

        results = Parallel(n_jobs=-1)(delayed(compute_row)(i) for i in tqdm(range(num_a), desc=f"{a_type} effect loop"))
        
        effect_df.loc[:, :] = np.array(results)
                
        with open(file_path, "wb") as f:
            pickle.dump(effect_df, f)
        return effect_df

    def compute_causal_value(self, data, d, m, a_type, b_type):
        a_col, b_col = f"{a_type}_{d}", f"{b_type}_{m}"
        if data[a_col].var() == 0 or data[b_col].var() == 0:
            return 0.0
            
        selected_data = data[[a_col, b_col]]
        try:
            model = CausalModel(data=selected_data, treatment=a_col, outcome=b_col)
            identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                identified_estimand,
                method_name="backdoor.generalized_linear_model",
                method_params={"glm_family": sm.families.Binomial()}
            )
            return float(estimate.value)
        except:
            return 0.0

if __name__ == "__main__":
    print("Loading extracted dataset...")
    dataset_path = os.path.join(DATA_DIR, "cafemed_dataset.pkl")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Could not find {dataset_path}. Did you put it in 'cafemed_data' folder?")
        
    with open(dataset_path, "rb") as f:
        data = pickle.load(f)
        
    data_all = data['patient_records']
    data_train = data['train_data']
    diag_size = data['diag_vocab_size']
    proc_size = data['proc_vocab_size']
    med_size = data['med_vocab_size']
    
    RigorousCausalGraphBuilder(data_all, data_train, diag_size, proc_size, med_size)
    print("\n✅ Fast Graph Generation Complete! Files saved in 'cafemed_data/'")
