# -*- coding: utf-8 -*-
import numpy as np
import pickle
import os
from gensim.models.keyedvectors import KeyedVectors
# Importing required modules
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.cluster import MiniBatchKMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigs
import numbers
from utils.generic import remove_unks_stopwords
from utils.generic import wordlist_to_phraselist_whereever_possible, look_for_phrases

class Embedding(object):
    def __init__(self, dictionary, max_sequence_length, phrase_embedding_enabled):
        self.dictionary = dictionary
        self.embedding_size = 0
        self.max_sequence_length = max_sequence_length
        self.indx2superindx3 = np.zeros(len(dictionary))
        self.indx2superindx5 = np.zeros(len(dictionary))
        self.indx2superindx7 = np.zeros(len(dictionary))
        self.contextthresh2accept = 0.7
        self.phrase_embedding_enabled = phrase_embedding_enabled


#    @log_time_delta
    def get_embedding(self, dataset_name, fname = None,language ="en", fresh = True, phrase_compiler_data = None):
        pkl_name="tmp/"+dataset_name+".subembedding.pkl"
        if  os.path.exists(pkl_name) and not fresh:
            return pickle.load(open(pkl_name,"rb"))
        if fname.endswith("bin"):

            embeddings_raw = KeyedVectors.load_word2vec_format(fname, binary=True)
            embeddings={x:y for x,y in zip(embeddings_raw.vocab,embeddings_raw.vectors)}
            embedding_size=embeddings_raw.vectors.shape[1]
        else:
            embeddings,embedding_size = self.load_text_vec(fname)

        sub_embeddings = self.get_subVectors(embeddings,embedding_size)
        self.embedding_size=embedding_size
        pickle.dump(sub_embeddings,open(pkl_name,"wb"))
        self.lookup_table = sub_embeddings
        # # categorize embedding vectors into clusters and then superclusters

        if self.phrase_embedding_enabled == 1:
            self.phrases = look_for_phrases(phrase_compiler_data)
            self.add_embedding_vectors_for_phrases(self.phrases)

        return sub_embeddings

    def get_subVectors(self,vectors,dim = 300):
        vocab= self.dictionary
        embedding = np.zeros((len(vocab),dim))
        count = 1
        import codecs
        with codecs.open("tmp/oov.txt","w",encoding="utf-8") as f:
            for word in vocab:
                if word in vectors:
                    count += 1
                    embedding[vocab[word]]= vectors[word]
                else:
                    f.write(word+"\n")
                    embedding[vocab[word]]= np.random.uniform(-0.5,+0.5,dim)#vectors['[UNKNOW]'] #.tolist()
        print( 'word in embedding',count)
        print( 'word not in embedding',len(vocab)-count)

#       Force the embedding of 'UNK' to be all zeros
        embedding[0,:] = 0
        return embedding

#    @log_time_delta
    def load_text_vec(self,filename=""):
        vectors = {}
        with open(filename,encoding='utf-8') as f:
            i = 0
            for line in f:
                i += 1
                if i % 100000 == 0:
                    print( 'epoch %d' % i)
                items = line.strip().split(' ')
                if len(items) == 2:
                    vocab_size, embedding_size= items[0],items[1]
                    print( ( vocab_size, embedding_size))
                else:
                    word = items[0]
                    if word in self.dictionary:
                        vectors[word] = items[1:]
        embedding_size = len(items[1:])
        print( 'embedding_size = {}'.format(embedding_size))
        print( 'done.')
        print( '{} words found in word2vec embedding.'.format(len(vectors.keys())))
        return vectors,embedding_size


    def branching(self, lst, stateindices):
        if len(stateindices)>1:
            # get 1st eigenvector of zeroed-mean-CovMtx
            dta = self.lookup_table[stateindices] - np.mean(self.lookup_table[stateindices], axis=0, keepdims=True)
            cov = dta.T.dot(dta)
            _, vec = eigs(cov, k=1)
            evec= np.real(vec.T[0])
            dta2 = self.lookup_table[stateindices].dot(evec)
            minx, maxx= np.min(dta2), np.max(dta2)
            middle = (minx+maxx)/2
            si0, si1= stateindices[np.where(dta2<middle)[0]], stateindices[np.where(dta2>=middle)[0]]
            lst[2], lst[3]= np.mean(self.lookup_table[si0], axis=0), np.mean(self.lookup_table[si1], axis=0)
            lst[0], lst[1]= self.branching([[]]*6, si0), self.branching([[]]*6, si1)
            lst[4], lst[5]= None, None
        else:
            return int(stateindices[0])
        return lst

    def generateEfficientClusterPredictorDtree(self, datatype=None):
        dtree=[[]]*6
        stateindices = np.array(list(range(len(self.lookup_table))))
        if datatype is not None:
            print('%s\t: branching process'%(datatype))
        self.dtree = self.branching(dtree, stateindices)
        # create supercluters for course-grained processing
        _ = self.embedcenters_indx2superindx()


    def embedcenters_indx2superindx(self, sublist = None, currentaddress = []):
        if sublist is None:
            sublist = self.dtree
            self.dtree[0] = self.embedcenters_indx2superindx(sublist[0], currentaddress)
            self.dtree[1] = self.embedcenters_indx2superindx(sublist[1], currentaddress)
            return None
        else:
            if isinstance(sublist, list):
                # add cluster center as new embedding vector
                if sublist[4] is None:
                    self.lookup_table = np.concatenate([self.lookup_table, np.expand_dims(sublist[2], axis=0)], axis=0)
                    sublist[4] = len(self.lookup_table)-1
                sublist[0] = self.embedcenters_indx2superindx(sublist[0], [*currentaddress, sublist[4]])

                if sublist[5] is None:
                    self.lookup_table = np.concatenate([self.lookup_table, np.expand_dims(sublist[3], axis=0)], axis=0)
                    sublist[5] = len(self.lookup_table) - 1
                sublist[1] = self.embedcenters_indx2superindx(sublist[1], [*currentaddress, sublist[5]])
            else: # here we reached the final index.
                self.indx2superindx3[sublist] = currentaddress[-3]
                if len(currentaddress)>4:
                    self.indx2superindx5[sublist] = currentaddress[-5]
                else:
                    self.indx2superindx5[sublist] = self.indx2superindx3[sublist]
                if len(currentaddress)>6:
                    self.indx2superindx7[sublist] = currentaddress[-7]
                else:
                    self.indx2superindx7[sublist] = self.indx2superindx5[sublist]
            return sublist

    ##########################################  multi-context word embedding codes  #######################################3
    def get_bag_of_words(self, textdata, ordered_sequence = False, dim_reduction = False):
        # remove unks and stopwords
        textdata2= remove_unks_stopwords(textdata)
        seqs=[]
        BoWs=np.zeros((len(textdata), len(self.dictionary)))
        for ii in range(len(textdata2)):
            # convert to sequence
            seqs.append( self.default_text_to_sequence(textdata2[ii]) )
            # BoW generation process
            BoWs[ii][seqs[-1]] = 1
        return seqs, BoWs


    def cluster_bag_of_words_to_contexts(self, BoWs, num_of_contexts = 1000):
        km = KMeans(n_clusters= num_of_contexts, init='random', n_init=10, max_iter=300, tol=1e-04, random_state=0, verbose=True)
        print('Wait, training the BoW clustering.')
        label = km.fit_predict(BoWs)        # km.fit(BoWs)
        print('done the BoW clustering training')
        centers = km.cluster_centers_
        centers[centers<0.1*np.max(centers, 1, keepdims=True)] = 0
        centers_inds = [np.where(centers[ii])[0] for ii in range(len(centers))]
        centers_intn = [centers[ii][centers_inds[ii]] for ii in range(len(centers))]
        return centers_inds, centers_intn, centers, label

    def assign_each_word_to_context_indices(self, textdata, num_of_contexts=1000, clusters_per_word= 4): ## Main function
        textdata2= textdata.copy()
        if self.phrase_embedding_enabled:
            textdata2 = [wordlist_to_phraselist_whereever_possible(itm, self.phrases) for itm in textdata2]
        seqs, BoWs = self.get_bag_of_words(textdata2, ordered_sequence = False, dim_reduction = False) ##todo: ordered_sequence, dim_reduction
        centers_inds, centers_intn, centers_BoW, cluster_indices = self.cluster_bag_of_words_to_contexts(BoWs, num_of_contexts=num_of_contexts) #TODO:keep track of them
        # define back_dictionary to convert index to word to keep track of each words
        self.back_dictionary = dict(list(zip(self.dictionary.values(), self.dictionary.keys())))
        # create embedding vector for each context (weighted average of word embedding vecs per cluster) and assign embeddign index to each cluster
        embedding_indices = []
        for kk in range(len(centers_inds)):
            self.lookup_table = np.concatenate([self.lookup_table, np.expand_dims(centers_intn[kk].dot(self.lookup_table[centers_inds[kk]])/sum(centers_intn[kk]), axis=0)], axis=0)
            embedding_indices.append(len(self.lookup_table) - 1)
        self.contexts_embedding_indices = np.asarray(embedding_indices)
        # list track of all word indices
        seqs_list, cind_list = [], []
        for ii in range(len(seqs)):
            seqs_list.extend(seqs[ii])
            cind_list.extend([cluster_indices[ii]]*len( seqs[ii] ))
        seqs_list, seqs_inds = np.unique(seqs_list, return_inverse=True)
        seqs_clus = [[0]*clusters_per_word]*(1+len(self.dictionary))
        cind_list = np.asarray(cind_list)
        for jj in range(len(seqs_list)):
            cinds = cind_list[np.where(seqs_inds == jj)[0]]
            cinds, ccnts = np.unique(cinds, return_counts=True)
            asort = np.argsort(ccnts)[::-1]
            cinds, ccnts = cinds[asort], ccnts[asort]
            if len(cinds)<clusters_per_word:
                cinds = np.array([*cinds]+[cinds[-1]]*(clusters_per_word-len(cinds)))
            seqs_clus[seqs_list[jj]] = cinds[:clusters_per_word]
        self.wordindex2clustercontexts = np.asarray(seqs_clus)
        self.contexts_centers_BoW = centers_BoW / np.sum(centers_BoW*centers_BoW, 1, keepdims=True)**0.5

    def default_text_to_sequence(self,sentence):
        if type(sentence) == str:
            sentence = sentence.lower().split()
        tokens= sentence# tokens = sentence[:self.max_sequence_length]   # tokens = [w for w in tokens if w not in stopwords.words('english')]
        seq = [self.dictionary[str(w)] if w in self.dictionary else self.dictionary['UNK'] for w in tokens]
        return seq

    def text_to_sequence(self, sentence):
        if len(sentence) == 0:
            return []
        if type(sentence) == str:
            sentence = sentence.lower().split()
        if self.phrase_embedding_enabled:
            sentence = wordlist_to_phraselist_whereever_possible(sentence, self.phrases)
        seq = [self.dictionary[str(w)] if w in self.dictionary else self.dictionary['UNK'] for w in sentence]

        BoW= np.zeros( len(self.dictionary) )
        sentence1_wrd, inds = remove_unks_stopwords([sentence], return_indices =True)

        sentence1_wrd, inds = sentence1_wrd[0], list(inds[0])
        seq= np.asarray(seq)
        sentence1_seq = seq[inds]
        if len(sentence1_seq) > 0:
            BoW[sentence1_seq] = 1/len(sentence1_seq)**0.5
            cluster_indices = np.reshape( np.stack(self.wordindex2clustercontexts[sentence1_seq],axis=0) , (-1) )
            cluster_centers = self.contexts_centers_BoW[cluster_indices]
            scores, cluster_indices = np.reshape( cluster_centers.dot(BoW), (len(sentence1_seq), -1) ), np.reshape( cluster_indices, (len(sentence1_seq), -1) )
            max_indices = np.argmax(scores, 1)
            max_scores = scores[list(range(len(max_indices))), max_indices]
            max_clusts = cluster_indices[list(range(len(max_indices))), max_indices]
            places2accept = np.where(max_scores>self.contextthresh2accept)[0]
            sentence1_seq[places2accept] = self.contexts_embedding_indices[max_clusts[places2accept]]
            seq[inds] = sentence1_seq
        return seq[:self.max_sequence_length]

    ########################################## phrase embedding ###########################################
    def add_embedding_vectors_for_phrases(self, phrases):
        import itertools
        phrases3, phrases2= phrases
        phrases3, phrases2 =phrases3.copy(), phrases2.copy()
        phrases3_keys, phrases2_keys =phrases3.copy(), phrases2.copy()
        len3, len2= len(phrases3), len(phrases2)
        # 3words
        phrases3 = [itm.split('_') for itm in phrases3]
        phrases3 = list(itertools.chain(*phrases3))
        phrases3_inds= np.asarray(self.default_text_to_sequence(phrases3))
        phrases3_embs= self.lookup_table[phrases3_inds]
        phrases3_embs= np.kron(np.eye(len3), 1/3*np.ones((1,3))).dot(phrases3_embs) #2save
        phrases3_vals = range(len(self.lookup_table), len(self.lookup_table)+len3 )
        self.dictionary = {**self.dictionary, **dict(zip(phrases3_keys, phrases3_vals))}
        self.lookup_table = np.concatenate([self.lookup_table, phrases3_embs], axis=0)
        # 2words
        phrases2 = [itm.split('_') for itm in phrases2]
        phrases2 = list(itertools.chain(*phrases2))
        phrases2_inds= np.asarray(self.default_text_to_sequence(phrases2))
        phrases2_embs= self.lookup_table[phrases2_inds]
        phrases2_embs= np.kron(np.eye(len2), 1/2*np.ones((1,2))).dot(phrases2_embs) #2save
        phrases2_vals = range(len(self.lookup_table), len(self.lookup_table)+len2 )
        self.dictionary = {**self.dictionary, **dict(zip(phrases2_keys, phrases2_vals))}
        self.lookup_table = np.concatenate([self.lookup_table, phrases2_embs], axis=0)
