# -*- coding: utf-8 -*-
"""Entry point: trains/evaluates one configuration (mode=run) or a hyper-parameter search (run_grid_search*).

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""
import torch
import random

import os
import models
import argparse
import pandas as pd
import pickle
from dataset import setup
from utils.model import train,test,save_model,save_performance,print_performance
from utils.io import parse_grid_parameters
from utils.generic import set_seed
from utils.params import Params
from os import path

def run(params):
    model = None
    if 'load_model_from_dir' in params.__dict__ and params.load_model_from_dir:
        print('Loading the model from an existing dir!')
        model_params = pickle.load(open(os.path.join(params.dir_name,'config.pkl'),'rb'))
        if 'lookup_table' in params.__dict__:
            model_params.lookup_table = params.lookup_table
        if 'sentiment_dic' in params.__dict__:
            model_params.sentiment_dic = params.sentiment_dic
        model = models.setup(model_params)
        model.load_state_dict(torch.load(os.path.join(params.dir_name,'model')))
        model = model.to(params.device)
    else:
        model = models.setup(params).to(params.device)

    bestperformance_valid, bestperformance_valid_epochnum=0,-1
    if not ('fine_tune' in params.__dict__ and params.fine_tune == False):
        print('Training the model!')
        bestperformance_valid, bestperformance_valid_epochnum= train(params, model)
        model = torch.load(params.best_model_file)
        os.remove(params.best_model_file)

    performance_dict = test(model, params)
    performance_dict['bestperformance_valid']= bestperformance_valid
    performance_dict['bestperformance_valid_epochnum']= bestperformance_valid_epochnum
    performance_str = print_performance(performance_dict, params)


    return performance_dict

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='running experiments on multimodal datasets.')
    parser.add_argument('-config', action = 'store', dest = 'config_file', help = 'please enter configuration file.',default = 'config/run.ini')
    args = parser.parse_args()
    params = Params()
    params.parse_config(args.config_file)
    params.config_file = args.config_file
    mode = 'run'
    if 'mode' in params.__dict__:
        mode = params.mode
    set_seed(params)
    params.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    if mode == 'run':
        results = []
        reader = setup(params)
        reader.read(params)
        params.reader = reader
        performance_dict = run(params)
        save_performance(params, performance_dict)

    elif mode == 'run_grid_search':
        if params.network_type[:4]=="MULT":
          nt='mult'
        else:
          nt= params.network_type
        params.parse_config('config/grid_search/'+nt+'_'+params.dataset_name+'.ini')

        print('Grid Search Begins.')
        if not 'grid_parameters_file' in params.__dict__:
            params.grid_parameters_file = nt+'.ini'

        grid_parameters = parse_grid_parameters(os.path.join('config','grid_parameters',params.grid_parameters_file))
        df = pd.DataFrame()
        if not 'output_file' in params.__dict__:
            params.output_file = 'eval/grid_search_{}_{}.csv'.format(params.dataset_name, params.network_type)
        for i in range(params.search_times):
            parameter_list = []
            merged_dict = {}
            for key in grid_parameters:
                value = random.choice(grid_parameters[key])
                parameter_list.append((key, value))
                merged_dict[key] = value
            print(parameter_list)
            params.setup(parameter_list)
            reader = setup(params)
            reader.read(params)
            params.reader = reader
            performance_dict = run(params)
            performance_dict['model_dir_name'] = params.dir_name
            merged_dict.update(performance_dict)
            df = df.append(merged_dict, ignore_index=True)
            df.to_csv(params.output_file, encoding='utf-8', index=True)

    elif mode == 'run_grid_search1':
        if params.network_type[:4].lower() == "mult":
            nt = 'mult'
        else:
            nt = params.network_type
        params.parse_config('config/grid_search/' + nt + '_' + params.dataset_name + '.ini')

        dicts_tuning_hyperparams_cases = params.parse_config1('config/' + 'elite_cases2tune' + '.ini')

        print('Grid Search Begins.')

        df = pd.DataFrame()
        if not 'output_file' in params.__dict__:
            params.output_file = 'eval/grid_search_{}_{}.csv'.format(params.dataset_name, params.network_type)

        if path.exists('grid_params.pkl'):
            grid_index, performance_list= pickle.load(open('grid_params.pkl','rb'))
        else:
            grid_index, performance_list= -1, [[]]*len(dicts_tuning_hyperparams_cases[0])
        numer=0
        while grid_index+1 < len(dicts_tuning_hyperparams_cases):
          numer+=1
          grid_index +=1
          parameter_list = []
          merged_dict = dicts_tuning_hyperparams_cases[grid_index]
          parameter_list = list(zip(list(merged_dict), list(merged_dict.values())))
          print(parameter_list)
          params.setup(parameter_list)
          reader = setup(params)
          reader.read(params)
          params.reader = reader
          performance_dict = run(params)
          performance_dict['model_dir_name'] = params.dir_name
          performance_list.append([parameter_list, performance_dict])
          merged_dict.update(performance_dict)
          df = df.append(merged_dict, ignore_index=True)
          df.to_csv(params.output_file, encoding='utf-8', index=True)
          # pull out if reached saved_times
          if numer > params.save_times and numer%params.save_times ==1:
            pickle.dump([grid_index, performance_list],open('grid_params.pkl','wb'))


    else:
        print('wrong input run mode!')
        exit(1)
