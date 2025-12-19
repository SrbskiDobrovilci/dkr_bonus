import pickle
import numpy as np
from datetime import date
from scipy import sparse
import random, time
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

NUM_OF_VERTICES=64719


def create_training_data(full_graph,year_start,years_delta,min_edges=1,edges_used=500000,vertex_degree_cutoff=10):
    """
    :param full_graph: Full graph, numpy array dim(n,3) [vertex 1, vertex 2, time stamp]
    :param year_start: year of graph
    :param years_delta: distance for prediction in years (prediction on graph of year_start+years_delta)
    :param min_edges: minimal number of edges that is considered
    :param edges_used: optional filter to create a random subset of edges for rapid prototyping (default: 500,000)
    :param vertex_degree_cutoff: optional filter, for vertices in training set having a minimal degree of at least vertex_degree_cutoff  (default: 10)
    :return:

    all_edge_list: graph of year_start, numpy array dim(n,2)
    unconnected_vertex_pairs: potential edges for year_start+years_delta
    unconnected_vertex_pairs_solution: numpy array with integers (0=unconnected, 1=connected), solution, length = len(unconnected_vertex_pairs)
    """
    print('\n\n\n\n')
    print('Creating the following data: ')
    
    print('    year_start: ', year_start)
    print('    years_delta: ', years_delta)
    print('    min_edges: ', min_edges)
    print('    edges_used: ', edges_used)
    print('    vertex_degree_cutoff: ', vertex_degree_cutoff)

    years=[year_start,year_start+years_delta]    
    day_origin = date(1990,1,1)

    all_G=[]
    all_edge_lists=[]
    all_sparse=[]
    all_degs=[]
    for yy in years:
        print('    Create Graph for ', yy)
        day_curr=date(yy,12,31)
        all_edges_curr=full_graph[full_graph[:,2]<(day_curr-day_origin).days]
        adj_mat_sparse_curr = sparse.csr_matrix((np.ones(len(all_edges_curr)), (all_edges_curr[:,0], all_edges_curr[:,1])), shape=(NUM_OF_VERTICES,NUM_OF_VERTICES))
        G_curr=nx.from_scipy_sparse_matrix(adj_mat_sparse_curr, parallel_edges=False, create_using=nx.MultiGraph)

        all_G.append(G_curr)
        all_sparse.append(adj_mat_sparse_curr)
        all_edge_lists.append(all_edges_curr)

        print('    Done: Create Graph for ', yy)
        print('    num of edges: ', G_curr.number_of_edges())

    all_degs=np.array(all_G[0].degree)[:,1]

    ## Create all edges to be predicted
    all_vertices=np.array(range(NUM_OF_VERTICES))
    vertex_large_degs=all_vertices[all_degs>=vertex_degree_cutoff] # use only vertices with degrees larger than 10.

    print('len(vertex_large_degs): ',len(vertex_large_degs))

    unconnected_vertex_pairs=[]
    unconnected_vertex_pairs_solution=[]

    time_start=time.time()
    while len(unconnected_vertex_pairs)<edges_used:        
        i1,i2=random.sample(range(len(vertex_large_degs)), 2)
        
        v1=vertex_large_degs[i1]
        v2=vertex_large_degs[i2]

        if v1!=v2 and not all_G[0].has_edge(v1,v2):
            if len(unconnected_vertex_pairs)%10**6==0:
                time_end=time.time()
                print('    edge progress (',time_end-time_start,'sec): ',len(unconnected_vertex_pairs)/10**6,'M/',edges_used/10**6,'M')
                time_start=time.time()

            is_bigger=False
            if all_G[1].has_edge(v1,v2):
                curr_weight=all_G[1].get_edge_data(v1,v2)[0]['weight']
                if curr_weight>=min_edges:
                    is_bigger=True
            unconnected_vertex_pairs.append((v1,v2))
            unconnected_vertex_pairs_solution.append(is_bigger)

    unconnected_vertex_pairs=np.array(unconnected_vertex_pairs)
    unconnected_vertex_pairs_solution=np.array(list(map(int, unconnected_vertex_pairs_solution)))

    all_edge_list=np.array(all_edge_lists[0])
    
    print('unconnected_vertex_pairs_solution: ',sum(unconnected_vertex_pairs_solution))
    
    return all_edge_list, unconnected_vertex_pairs, unconnected_vertex_pairs_solution

if not ('full_dynamic_graph_sparse' in locals() or 'full_dynamic_graph_sparse' in globals()):
    print('Read full graph')
    with open('all_edges.pkl', "rb" ) as pkl_file:
        full_dynamic_graph_sparse_read = pickle.load(pkl_file)
        
    full_dynamic_graph_sparse=[]
    cc=0
    for edge in full_dynamic_graph_sparse_read:
        if edge[0]!=edge[1]:
            full_dynamic_graph_sparse.append(edge)
        else:
            print(cc,': ',edge) 
            
    full_dynamic_graph_sparse_read=[]        

else:
    print('already stored all_edges')

print('done')

all_vertex_degree_cutoff=[25,5,0]
all_delta=[1,3,5]
all_min_edges=[1,3,5]

for curr_vertex_degree_cutoff in all_vertex_degree_cutoff:
    for current_delta in all_delta:
        for current_min_edges in all_min_edges:
            print('---')
            year_start=2020-current_delta
            train_dynamic_graph_sparse,train_edges_for_checking,train_edges_solution = create_training_data(
                full_graph=np.array(full_dynamic_graph_sparse),
                year_start=year_start,
                years_delta=current_delta,
                min_edges=current_min_edges,
                edges_used=1e7,
                vertex_degree_cutoff=curr_vertex_degree_cutoff
            )
            print('current_delta: ',current_delta, '; curr_vertex_degree_cutoff: ', curr_vertex_degree_cutoff, '; current_min_edges: ', current_min_edges)
            print('len(train_dynamic_graph_sparse): ',len(train_dynamic_graph_sparse))
            curr_file_name="SemanticGraph_delta_"+str(current_delta)+"_cutoff_"+str(curr_vertex_degree_cutoff)+"_minedge_"+str(current_min_edges)+".pkl"
    
            with open(curr_file_name, "wb") as output_file:
                pickle.dump([
                    train_dynamic_graph_sparse,
                    train_edges_for_checking,
                    train_edges_solution,                
                    year_start,
                    current_delta,
                    curr_vertex_degree_cutoff,
                    current_min_edges
                    ], output_file)    
    