from __future__ import annotations
import numpy as np
from memory_functions import TypeLabel
from collections import defaultdict
from copy import deepcopy
import csv
import os
from typing import Dict, List, Tuple, Any , Optional, Union,Set, FrozenSet,Iterable,Hashable

import sys
import copy
import threading
import time
import heapq
import pickle
import subprocess
from collections import deque
import itertools
import random
#manager = Manager()

# Sentinel for wildcard/"any" condition in feature-relaxation
class ANY_TYPE:
    def __eq__(self, other):
        return True
    def __req__(self, other):
        return True
    def __hash__(self):
        return hash('ANY')
    def __repr__(self):
        return "ANY"
ANY = ANY_TYPE()
# Global settings
MAX_ACTIVE_THREADS = 20

# Global thread manager (priority queue: min-heap based on stimulus)
active_threads_heap = []  # Format: [(stimulus, timestamp, pattern_id, pattern_instance)]
active_threads_lock = threading.Lock()
active_patterns = {}   # Tracks running threads by pattern_id
active_pattern_names = {}

#Pattern log writing done in receivesnapshot in the episodic memory
log_patterns = False

file_iteration = 6
desired_patterns = [('agent','state','8'),('agent','state','7')]
log_file = f"Pattern_logs\Condition_history{file_iteration}.txt"
sequence_file = None#f"Pattern_logs\Sequence_history{file_iteration}.txt"
log_deque = deque()#Local deque for logging

MEMORY_DIR = "execution_time_memory_files"

# Make sure the folder exists
os.makedirs(MEMORY_DIR, exist_ok=True)

def save_dict_to_file(data: dict, pattern_id: int, mem_type: str, directory: str = "."):
    """
    Saves a dictionary to disk with an auto-generated filename.

    :param data: The dictionary to save.
    :param pattern_id: Unique pattern identifier.
    :param mem_type: 'semantic' or 'episodic'.
    :param directory: Folder where to save (default current).
    """
    filename = os.path.join(directory, f"{pattern_id}_{mem_type}.pkl")
    with open(filename, "wb") as f:
        pickle.dump(data, f)
    #print(f"Saved {mem_type} memory for Pattern {pattern_id} to {filename}")

def load_dict_from_file(pattern_id: int, mem_type: str, directory: str = "."):
    """
    Loads a dictionary from disk based on pattern_id and memory type.

    :param pattern_id: Unique pattern identifier.
    :param mem_type: 'semantic' or 'episodic'.
    :param directory: Folder to load from (default current).
    :return: The loaded dictionary.
    """
    filename = os.path.join(directory, f"{pattern_id}_{mem_type}.pkl")
    with open(filename, "rb") as f:
        data = pickle.load(f)
    #print(f"Loaded {mem_type} memory for Pattern {pattern_id} from {filename}")
    return data

def delete_pattern_files(pattern_id: int, directory: str = "."):
    """
    Deletes all disk files associated with a pattern ID:
        - semantic
        - episodic
        - resolved
        - unresolved

    :param pattern_id: Unique pattern identifier.
    :param directory: Folder to delete from (default current).
    """
    suffixes = ["semantic", "episodic", "resolved", "unresolved"]
    for suffix in suffixes:
        filename = os.path.join(directory, f"{pattern_id}_{suffix}.pkl")
        if os.path.exists(filename):
            os.remove(filename)
            #print(f"Deleted {filename}")


class Instance:
    '''A thing that exist with similar features.
    Something identifies. Contains some parameters.
    Parameters follow a rule or rules. '''
    def __init__(self):
        self.label = None#Is a tuple containing strings
        self.value = None#Last value used for the instance
        self.initialised = False
        self.defined_results = {
            "v0<v1": None,
            "v0>v1": None,
            "v0=v1": None,
            "v0!=v1": None
        }#Dictionary with function name and its result true or false. Initialises as None
        self.set_type = None
        self.stimulus = 0.0
        
    def get_label(self):
        return self.label
    
    def get_rules(self):
        return self.defined_results
    
    def increases(self, old_value,new_value):
        return new_value > old_value
    
    def decreases(self, old_value,new_value):
        return new_value < old_value
    
    def constant(self, old_value,new_value):
        return new_value == old_value

    def different(self, old_value,new_value):
        return new_value != old_value
    
    def is_type(self, old_value,new_value):
        
        return old_value == type(new_value)    
    
    def run_tests(self, new_value):
        #All test functions
        tests = {
            "v0<v1": self.increases,
            "v0>v1": self.decreases,
            "v0=v1": self.constant,
            "v0!=v1": self.different
        }
        if self.set_type == np.ndarray or self.set_type == list:
            
            #Loop through test funktions
            for name, func in tests.items():
                #Get the list of results
                result_list = self.defined_results.get(name)
                #Check it through
                for i, value in enumerate(result_list):
                    #If the result should be True
                    
                    #Evaluate the new value
                    result = func(self.value[i],new_value[i])

                    #Used to be a check over just those rules defined as True
                        #If it fails return false
                    if result != value:
                        return False
        else:

            #Loop through test funktions
            for name, func in tests.items():
                # Test those conditions that apply
                
                    #Do the test funktion
                result = func(self.value,new_value)
                    #If it fails return false
                if result != self.defined_results.get(name):
                    return False
        return True
    
    def define_tests(self, new_value):
        #All test functions
        tests = {
            "v0<v1": self.increases,
            "v0>v1": self.decreases,
            "v0=v1": self.constant,
            "v0!=v1": self.different
        }
        results = {}
        #If the values datatype remains consistent
        if type(new_value) == type(self.value):
            self.set_type = type(new_value)

        #Loop through test funktions when the input value is consistently a list or array
        if self.set_type == np.ndarray or self.set_type == list:
            for name, func in tests.items():
                
                result = tuple(func(self.value[i],new_value[i]) for i,val in enumerate(new_value))
                #print(f"Rules defined by {self.label} for rule {name} as {result} from {new_value}")
                results[name] = result
            self.defined_results = results
        
        else:#If the value is just a number or inconsistent do non recursive rules
        
            for name, func in tests.items():
                result = func(self.value,new_value)
                results[name] = result
            self.defined_results = results

    def __call__(self, label, value, stimulus = 0.0):
        #This is how instance is used
        if stimulus != 0.0:
            self.stimulus = stimulus[1][0]#Vas []
        
        #First up is when the instance is first created
        if self.label == None:
            self.label = label#Identifier label of this instance
            self.value = value#Just one
            return False #Was True
        elif not self.initialised:
            #Second row comes so define rules
            self.define_tests(value)
            #Update value
            self.value = value#Just one
            self.initialised = True#After second row becomes true
            return True
        else:
            #Check if rules are followed
            followed = self.run_tests(value)
            if followed:
            #If yes update value and return True
                #print(f"Rules followed by {self.label} with rules {self.defined_results}")
                self.value= value

                return True
            else:
                #If not update rules and value and return False
                #print(f"Rules not followed by {self.label} with rules {self.defined_results}")
                self.define_tests(value)
                self.value= value

                return False
        
class EpisodicMemory:
   

    def __init__(self, agent):
        
        self.point_memory = {}#time:[[point_key,point_stack,label_key],[point_key,point_stack,label_key],...]

        #Stores all existing instances at a time
        self.instance_buffer = {}#Uses time as key, contains dictionaries that uses label as key. label: [instance, Value,current_rules]
        
        self.agent = agent
        #For file writing
        self.instance_index = 0#Create new instance names for the datalog as those come up. Names of form IN where N is the value of this parameter
        self.recording_names = {}
        #self.data_row = [None]*20
        self.old_instances = {}#The row of instances from the previous timestep, uses labels as key label: [instance,value,rules]
        self.event_buffer = []#Holds N number of recent events [labels,rules,time]

        self.semantic_memory = SemanticMemory(self)
        self.event_buffer_len_limit = 50

  
        
    def encodePosition(self, position, value, label_key, time):
        '''Position is a list containing x,y tuples and value is list with single values matching the dimension of position list.
        Encoding works by summing up all x, y and value components and dividing by the amount. Then a key is created with the format norm(x) norm(y) norm(z) len(position)
        This is reurned and used to save the positions to dictionary
        label key is of form ['SM', 'self', 'location']'''
        xy_array = np.array(position)  # Shape: (N, 2)
        z_array = np.array(value)    # Shape: (N,)

        # Step 1: Create a mask where z >= 0.1
        mask = z_array >= 0.1
        #print(xy_array.shape)
        #print(z_array.shape)
        #print(mask.shape)
        # Step 2: Apply the mask
        masked_xy = xy_array[mask]
        masked_z = z_array[mask]

        # Step 3: Compute sums only from unmasked (valid) rows
        sum_x = np.sum(masked_xy[:, 0])
        sum_y = np.sum(masked_xy[:, 1])
        sum_z = np.sum(masked_z)
        length = np.sum(mask)
        if length == 0:
            return None
        point_key = np.array([sum_x/length, sum_y/length, sum_z/length, length])

        point_stack = np.column_stack((masked_xy[:, 0], masked_xy[:, 1], masked_z)) #shape(N,3)

        if time not in self.point_memory:
            self.point_memory[time] = [[point_key,point_stack,label_key]]
        else:
            self.point_memory[time].append([point_key,point_stack,label_key])
        
        #if label_key == ['SM', 'self', 'location']:
            #print(point_key)
        return point_key


    def receive_snapshot(self, snapshot, vector):
        '''Make instances out of observations and the vector using label and value.
        Keep existing instances and update values, instances return True if rules are followed and false if not.
        Buffer contains the eval from current time and the rules used for the evaluation. So rules are from previous timestep in the buffer.
        Event log contains new rules if instance activates and old rules if it deactivates
        
        Encoding stores pointclouds to point memory but vector is currently not stored'''
        global log_patterns
        global log_file
        global log_deque
        #Empty out the datarow
        #data_row = [None]*20

        #Dump the deque of discovered patterns to file
        if log_patterns:
            with open(log_file, "a") as f:
                    # Snapshot current deque size
                n = len(log_deque)
                for _ in range(n):
                    row = log_deque.popleft()
                    f.write(row + "\n")
        #Empty dictionary for instances that exist at this cycle. Used for instance management
        existing_instances = {}
        time = vector[-1]

        #List for events in this cycle 
        events = []#[observation_label,stimulus,Value,current_rules]

        hit_flag = False

        #Manage event buffer lenght by removing from the beginning
        buffer_len = len(self.event_buffer)
        if buffer_len > self.event_buffer_len_limit:
            self.event_buffer = self.event_buffer[-self.event_buffer_len_limit:]

        #Loop through all incoming observations
        for observation in snapshot:
            #Get the content of the observation
            content = observation.getcontent()#Labels content[0:3]
            #print(observation.type) => SM-visual-0-position-value-role-stimulus
            #Encodes the point arrays to numerical encoding and saves points into point memory
            point_key = self.encodePosition(content[3][1], content[4][1], content[0:3], time)

            #If a observation happens to be empty
            if point_key is None:
                continue
            #Create usable label key using all terms
            observation_label = (content[0], content[1], content[2])
            
            if observation_label == ('SM', 'touch', 'hit'):
                #print("New touch memory")
                hit_flag = True
            #Handle the first time
            if observation_label not in self.old_instances:
                
                #Create new instance
                instance = Instance()
                #Run it with values
                Value = instance(observation_label,point_key,content[6])#Add label, value and stimulus
                #Set it to the dictionary containing the current ones
                existing_instances[observation_label] = [instance,Value,instance.get_rules()]#(observation_label,point_key)
            else:
                
                    #Get the instance
                instance = self.old_instances[observation_label][0]
                current_rules = instance.get_rules()#The rules might update after evaluation so these are captured now!!!!!
                    #Run it to get the result
                Value = instance(observation_label,point_key,content[6])
                    #Add it to current instances
                existing_instances[observation_label] = [instance,Value,current_rules]

                #Activation event registration. Include the instance tha just become true and has now rules
                if self.old_instances[observation_label][1] == False and Value == True:
                    events.append([observation_label,instance.stimulus,Value,instance.get_rules().copy()])
                    self.event_buffer.append([observation_label,instance.get_rules().copy(),time])
                #Deactivation event registration. Include old rules
                elif self.old_instances[observation_label][1] == True and Value == False:
                    events.append([observation_label,instance.stimulus,Value,current_rules])
                

        for i in range(len(vector) - 1):
            vector_value = vector[i]
            
            vector_name = ("agent","state",str(i))
            #print(vector_name)
                #If this label has existing instance from previous round
            if vector_name in self.old_instances:
                    #Get the instance
                instance = self.old_instances[vector_name][0]
                #Take the current set of rules
                current_rules = instance.get_rules()
                    #Run it to get the result
                Value = instance(vector_name,vector_value)
                    #Add it to current instances
                existing_instances[vector_name] = [instance, Value, current_rules]
                #Activation event registration
                if self.old_instances[vector_name][1] == False and Value == True:
                    
                    events.append([vector_name,instance.stimulus,Value,instance.get_rules().copy()])
                    self.event_buffer.append([vector_name,instance.get_rules().copy(),time])
                #Deactivation event registration
                elif self.old_instances[vector_name][1] == True and Value == False:
                    
                    events.append([vector_name,instance.stimulus,Value,current_rules])
            else:
                    #Did not exist in the previous run so create a new one
                instance = Instance()
                    #Add its data to data row
                
                Value = instance(vector_name,vector_value)
                current_rules = instance.get_rules()
                    #Add it to dictionary
                existing_instances[vector_name] = [instance, Value,current_rules]

        #Write the datarow
        if False:
            filename = "C:\\Users\\VA23007835.VA\\Documents\\autonomy\\pattern_capture_data\\basic_instance_patterns.csv"
            with open(filename, mode="a", newline='') as file:
                writer = csv.writer(file)
                writer.writerow(data_row)

        #Add events when a label dissabbears
            
        old_key_disappears = set(self.old_instances) - set(existing_instances)
            
            #If a key dissappears 
        if old_key_disappears != set():
            for dissappeared_label in old_key_disappears:
                #add a dissappeared instance event
                events.append([dissappeared_label,self.old_instances[dissappeared_label][0].stimulus,False,self.old_instances[dissappeared_label][2]])
        #result_line = str(match)+" "
        #for key in existing_instances.keys():
            #result_line += str(key)+": "+str(goal_set[key][1])
        #print(result_line)


        #Update current instances to old
        self.old_instances = existing_instances

        #Store the memory of existing instances
        self.instance_buffer[time] = existing_instances#[instance, Value,current_rules]

        #Semantic can run after 30 events
        if buffer_len >= self.event_buffer_len_limit:
            self.semantic_memory.process(events,time,self.event_buffer.copy())

        if hit_flag:#A hit has been registered. 
            #self.point_memory[time] = [point_key,point_stack,label_key]
            #point_stack = np.column_stack((X, Y, Z)) shape N,3
            #SM-self-location
            recall_fields = []#Fill with point stack, role,new label, stimulus
            for t in range(30):
                old_time = time-t
                point_memories = self.point_memory[old_time]
                for point_memory in point_memories:
                    if point_memory[2] == ('SM', 'self', 'location'):
                        recall_fields.append((point_memory[1],-1,('LTM','self','location'),1))#point stack, role,new label, stimulus point_stack = np.column_stack((X, Y, Z)) shape N,3
                    if point_memory[2] == ('SM', 'visual', '0') or point_memory[2] == ('SM', 'visual', '2'):#visual-open
                        recall_fields.append((point_memory[1],1,('LTM','visual','ANY'),1))
            return recall_fields
        
        return None

class SemanticMemory:
    """
    SemanticMemory tracks goal-triggered conditions and learns causal sequences over time.
    Works as goal row (current row during runtime) oriented. Patterns are named based on labels and rules of the goal row.
    Each pattern can contain failed these rules and succeeded with these rules. NOT IMPLEMENTED IN SEMANTIC PATTERN
    For each set of conditions it needs to be cross referenced to existing patterns. If certain set of conditions comes, some patterns might indigate that there should be 
    a particular goal included. In turn the goals are used to create new ones and check if there is pre existing pattern in there and if yes it should have correct conditions.
    Failure of goal with out the same conditions needs to be considered
    """

    def __init__(self, episodic):
        #Patterns contains a dictionary for tuple formatted labels that contain pattern instances using tuple of rule results as a key => (True,False,True) etc..
        #Change this to hierarchical dictionary of dict(L1:dict(L2:dict(L3:dict(rule results: pattern))))
        self.patterns = {} #dict(L1:dict(L2:dict(L3:dict(tuple(rule results): pattern))))
        self.episodic = episodic

    def make_ruletuple(self, rules):
        if rules == None:
            rule_tuple = (None)
        elif any(isinstance(v, list) for v in rules.values()):
            rule_tuple = tuple(
                                val
                                for sublist in rules.values()
                                for val in sublist
                                )
        else:
            rule_tuple = tuple(rules.values())#Tuple of False True or all None values
        return rule_tuple
    
    def process(self,events, T0,event_buffer):
        '''events is a list of instance events at time T0. List items are of form [label,stimulus,evaluation,rules].
        Label is a triple of form (L1,L2,L3), stimulus is a float value, evaluation is Boolean (True for activating False for deactivating) rules is a dictionary containing 
         boolean values of each of the observations value components. 

         evaluation and rules 
          
           T0 is the time stamp from witch the events are from.
            
            Event buffer contains 30 or more [label,rules,time] where each one is a activation event and goes from oldest to newest. and time is the moment of appearance of the event in a buffer
            It also only contains activations'''
        global log_patterns
        global sequence_file


        if log_patterns and sequence_file is not None:
            with open(sequence_file, "a") as f:
                    # Snapshot current deque size
                row = f"{T0}"
                
                for label,rules,time in event_buffer:
                    row = row+f",({label},{rules})"
                f.write(row+"\n")
        
        for goal_label,goal_stimulus,goal_evaluation,goal_rules in events:# (L1,L2,L3): [instance, Value,current_rules]

            known = False#If this is false create a new pattern
            label_patterns = None#Dictionary that uses rules as key for a specific label with 3 terms

            rule_tuple = self.make_ruletuple(goal_rules)
            L1,L2,L3 = goal_label

            #Filter out itself from the event buffer. 
            goals_event_buffer = event_buffer#[item for item in event_buffer if not (item[0] == goal_label)]# and item[1] == goal_rules)]


            #Manage pattern objects in the nested dictionary
            if L1 in self.patterns:
                L1_patterns = self.patterns[L1]
                if L2 in L1_patterns:
                    L2_patterns = L1_patterns[L2]
                    if L3 in L2_patterns:
                        label_patterns = L2_patterns[L3]
                        if rule_tuple in label_patterns:
                            known = True
                        else:
                            label_patterns[rule_tuple] = None
                    else:#L3 not found
                        self.patterns[L1][L2][L3] = {rule_tuple:None}
                    label_patterns = self.patterns[L1][L2][L3]
                else:#L2 not found
                    self.patterns[L1][L2] = {L3:{rule_tuple:None}}
                    label_patterns = self.patterns[L1][L2][L3]
            else:#L1 not found so fully new
                self.patterns[L1] = {L2:{L3:{rule_tuple:None}}}
                label_patterns = self.patterns[L1][L2][L3]


            #If known is false create a new pattern and insert it into label patterns dictionary
            #If its true take it and update it
            
            if known:#Take the time and evals and update
                
                label_patterns[rule_tuple].update(T0,goal_stimulus,goal_evaluation,goals_event_buffer)
            else:
                #print(type(evaluation))
                #print(type(goal_rules))
                #print(type(L3))
                
                new_pattern = Pattern((L1,L2,L3),goal_rules,T0,goal_evaluation,goals_event_buffer,self,self.episodic)
                #print(type(new_pattern))
                label_patterns[rule_tuple] = new_pattern
                #print("New print")
                #print(self.patterns)
        #print(active_pattern_names.values())  


class Pattern:
    """
    Represents a goal pattern over one or more Instance objects.

    Attributes:
        labels: Tuple of target label-triples defining the goal pattern.
        evals: Tuple of booleans indicating expected Ev values for each label.
        rules: Tuple of optional rule-dicts for each label.
        timestamp: int timestamp when the pattern was created or updated.
        storage: Dict mapping evals-tuples to [resolved_flags_list, times_list, confirmed_conditions].
        possible_storage: Dict mapping evals-tuples to possible condition sets.
        semantic_mem: Reference to external semantic memory.
        episodic_mem: Reference to external episodic memory.

        evals contain currently instance True or false. Add pattern evals to it so it can have record of this instance eval can or can not happen
    """
    def __init__(self,labels,rules,timestamp,event_evaluation,event_buffer,semantic_memory,episodic_memory):
        

        #Labels and rules are used to identify a pattern
        self.labels = labels  #Tuple (L1,L2,L3)

        self.rules = rules  #None, dict(key1:None, key2:None,...), dict(key1:bool, key2:bool,...), dict(key1:[bool,bool,...], key2:[bool,bool,...],...)

        self.semantic_mem = semantic_memory
        self.episodic_mem = episodic_memory

        # Storage structures
        #Event buffer sequences 
        self.activation_sequences = {}#time (of the event): (set(instances),dict{instance:time of instance})
        self.deactivation_sequences = {}

        #Selected set of intersections for activations and deactivations that aim to represent all appearances
        self.activation_selection = []#One or more items like [set(instances),[times]] where set is intersection of all sequences that have timestamps in times
        self.deactivation_selection = []

        self.failed_activation_selection = []#Sets of failed intersections
        self.failed_deactivation_selection = []

        
        #If this is a activation event
        if event_evaluation:#Self filtering happens in semantic memory process
            self.activation_sequences[timestamp] = self.buffer_to_set(event_buffer,self_filter = True)#buffer was a list with items like [label,rules,time] and converts to dict with (label,rules):time
        else:
            self.deactivation_sequences[timestamp] = self.buffer_to_set(event_buffer, self_filter = True)#buffer was a list with items like [label,rules,time]

        
        self.stop_flag = False

        self.thread_data_buffer = deque() #[time,evaluation,event_buffer] for each appearance

        #Unique id for threadding
        self.pattern_id = id(self)
        self.thread = None

    def induce_goal(self):
        #Just as a memo. 
        #The selection witch is the most complite would be tried.
        #If it does not result in goal appearing mark it as failed. And start reprosessing.
        #If selection works do nothing for selections. or possibly mark correct?
        #If partial happens pattern update gets called before this finishes so add a variable currently calling that indigates something is under way
        pass

    def buffer_to_dict(self, buffer):
        result = defaultdict(list)
        for label, rules, time in buffer:
            rule_key = self.make_ruletuple(rules)
            result[(label, rule_key)].append(time)
        return result
    
    def buffer_to_set_non_ordering(self, buffer):
        result = set()
        for label, rules, time in buffer:
            rule_key = self.make_ruletuple(rules)
            result.add(tuple((label, rule_key)))
        return result
    def buffer_to_set(self, buffer, self_filter = False):
        #Self filtering happens in semantic memory process
        #Keeps the newest instance in the set
        seen = {}

        cut_from_time = None
        if self_filter:
            this_buffer = [item for item in buffer if not (item[0] == self.labels)] 
        else:
            this_buffer = buffer
        # Iterate from end to start so rightmost survives
        for label, rules, time in reversed(this_buffer):
            rule_key = self.make_ruletuple(rules)
            key = (label, rule_key)
            
            if key not in seen:
                seen[key] = time  # Time is the event time of each instance
            elif time > seen[key]:
                seen[key] = time


        # Convert keys to a set
        result = set(seen.keys())
        return (result,seen)
    
    def make_ruletuple(self, rules):
        if rules == None:
            rule_tuple = (None)
        elif any(isinstance(v, list) for v in rules.values()):
            rule_tuple = tuple(
                                val
                                for sublist in rules.values()
                                for val in sublist
                                )
        else:
            rule_tuple = tuple(rules.values())#Tuple of False True or all None values
        return rule_tuple
    
    def get_resolved(self):
        #Return all resolved conditions
        result = []
        if self.resolved:
            #If there are resolved conditions return those
            for key, value in self.resolved:
                result = result + value
            return result

        else:
            return None   

    def goal_in_resolved(self, labels, rules):
        '''Returns a list of resolved conditions if the given goal defined by the label and rules 
        was in the detection time of the pattern'''
        detection_times = []
        resolved_conditions = []
        goal_seen = False
        #If there anyresolved conditions for this pattern
        if self.resolved:
            #Gather all times of the pattern
            for times in self.times.values():# => {evals1: times, evals2: times , ...}
                detection_times = detection_times + times
            #Go through the times and check does the goal exist
            for time in detection_times:
                #Check if the given labels are in the row
                if labels in self.episodic_mem.instance_buffer[time]:
                    
                    #Check if the rules match
                    if self.episodic_mem.instance_buffer[time][labels][2] == rules:
                        goal_seen = True
                        break
            if goal_seen:
                for evals, conditions in self.resolved.items():
                    resolved_conditions = resolved_conditions+ conditions
                    

        return resolved_conditions
    
    def update(self, timestamp, stimulus,event_evaluation,event_buffer):
        '''timestamp is the time of this moment
        stimulus is for this current moment
        event_evaluation designates activation or deactivation
        event buffer is a list that contains [label,rules,T] and excludes itself based on rules and labels'''

        
        #Self filtering happens in semantic memory process
        # Check if this Pattern is already running
        if self.pattern_id in active_patterns:
            #Add the new data for threadding buffer
            self.thread_data_buffer.append([timestamp, event_evaluation,event_buffer])
            return

        #Check for thread start justification
        if event_evaluation:
            can_run_thread = len(self.activation_sequences) >= 1
            if not can_run_thread:
                self.activation_sequences[timestamp] = self.buffer_to_set(event_buffer, self_filter = True)#time (of the event): (set(instances),dict{instance:time of instance})
                return
        else:
            can_run_thread = len(self.deactivation_sequences) >= 1
            if not can_run_thread:
                self.deactivation_sequences[timestamp] = self.buffer_to_set(event_buffer, self_filter = True)#time (of the event): (set(instances),dict{instance:time of instance})
                return

        #If the thread is not allready running and the pattern can start running
        self.thread_data_buffer.append([timestamp, event_evaluation,event_buffer])

        with active_threads_lock:
            
            # Decide whether to start
            if len(active_threads_heap) < MAX_ACTIVE_THREADS:
                #print(f"Pattern {self.labels} starts prosessing. ")
                self._start_processing_thread(stimulus, self.pattern_id)
            else:
                lowest_stimulus, lowest_pattern_id, lowest_pattern = active_threads_heap[0]

                if stimulus > lowest_stimulus:
                    # Signal lowest priority thread to stop
                    lowest_pattern.stop_flag = True
                    
                    # Start this higher priority thread
                    self._start_processing_thread(stimulus, self.pattern_id)

    def _start_processing_thread(self, stimulus, pattern_id):
        """
        Helper method to start the processing thread.
        """
        self.stop_flag = False  # Reset stop flag of this thread
        #print(f"Pattern {self.labels} starts prosessing. ")
        thread = threading.Thread(target=self.run_thread, daemon=True)
        thread.start()

        #Not needed as the function is called from update using with threadlock
        #with active_threads_lock:
        heapq.heappush(active_threads_heap, (stimulus, pattern_id, self))
        active_patterns[pattern_id] = thread
        active_pattern_names[pattern_id] = self.labels

    def run_thread(self):
        """
       
        """
        global log_deque
        global desired_patterns
        try:
            #self.thread_data_buffer contains [timestamp(of the goal event), event_evaluation,event_buffer] items
            # event buffer contains [label,rules,time(of the condition event)] items
            
            num_buffer_events = len(self.thread_data_buffer)
            i = 0

            #Switch to true when finding new intersections
            select_activations = False
            select_deactivations = False
            #new_activations = False
            #new_deactivations = False

            #Activation sequences is a dictionary with time keys that contain instance sets of that time
            #Selection is a list that contains [set(instances),[sequencetimes]] where set is the intersection of all sequences that have timestamps in the list
            #Failed is a list containing these intersection sets that have been determined as failed

            #Process all new activations or deactivations in the deque
            while i < num_buffer_events:
                event = self.thread_data_buffer.popleft()#One event from a buffer. events contain event_time,event_evaluation,event_buffer

                
                
                new_time = event[0]
                #If this is a deactivation event it is possible that the sequence might need to be filtered so that item times only start from the previous activation 

                #If its a activation event and there are 2 or more allready
                if event[1] and len(self.activation_sequences) >= 1:
                    #Start searching activation intersections between self.activation_sequences.values and event[2]
                    #new_activations = True
                    
                     
                    new_sequence = self.buffer_to_set(event[2], self_filter= True)#(set(instances),dict{instance:time of instance})

                    #Function call with new sequence
                    self.update_selections(1,self.activation_selection,self.activation_sequences,new_time,new_sequence,self.failed_activation_selection,self.deactivation_selection,self.failed_deactivation_selection)

                    if desired_patterns and self.labels in desired_patterns:
                        datarow = f"1,{self.labels},{self.rules},{len(self.activation_sequences)},{len(self.activation_selection)},{len(self.failed_activation_selection)}:"
                        if self.activation_selection:
                            for selection in self.activation_selection:
                                datarow = f"{datarow}{selection},"
                        log_deque.append(datarow)
                    

                elif event[1]:
                    #Add the sequence with out starting search
                    new_sequence = self.buffer_to_set(event[2], self_filter= True)#(set(instances),dict{instance:time of instance})
                    self.activation_sequences[event[0]] = new_sequence#key (goal event time): dict((label,rules):time(of the condition event))
                elif not event[1] and len(self.deactivation_sequences) >= 2:
                    #Start searching deactivation intersections between self.activation_sequences.values and event[2]
                    #new_deactivations = True
                    new_sequence = self.buffer_to_set(event[2])#(set(instances),dict{instance:time of instance})

                    self.update_selections(0,self.deactivation_selection,self.deactivation_sequences,new_time,new_sequence,self.failed_deactivation_selection,self.activation_selection,self.failed_activation_selection)
                    
                    if desired_patterns and self.labels in desired_patterns:
                        datarow = f"0,{self.labels},{self.rules},{len(self.deactivation_sequences)},{len(self.deactivation_selection)},{len(self.failed_deactivation_selection)}:"
                        if self.deactivation_selection:
                            for selection in self.deactivation_selection:
                                datarow = f"{datarow}{selection},"
                        log_deque.append(datarow)
                    
                elif not event[1]:
                    #Add the sequence with out starting search
                    new_sequence = self.buffer_to_set(event[2], self_filter= True)#(set(instances),dict{instance:time of instance})
                    self.deactivation_sequences[event[0]] = new_sequence#key (goal event time): dict((label,rules):time(of the condition event))
                i += 1

             
        finally:
           
            # Cleanup from global tracking
            with active_threads_lock:
                active_patterns.pop(self.pattern_id, None)
                active_pattern_names.pop(self.pattern_id, None)
                for i in range(len(active_threads_heap)):
                    if active_threads_heap[i][1] == self.pattern_id:
                        active_threads_heap.pop(i)
                        heapq.heapify(active_threads_heap)
                        break

    

    def update_selections(self,type,#Type 1 = activation type = 0 deactivation
        selection: List[List],                 # [[set(items), [times]], ...]
        sequences: Dict[Hashable, Set],        # {time: set(items)}
        t_new: Hashable,                       # new time key
        S_new_un_filtered ,                  # new sequence set (set(instances),dict{instance:time of instance})
        failed_selections: List[Set[Hashable]], # list of sets that are known-bad “cores”
        counter_selection: List[List],#For activation this is deactivation for deactivation this is activation
        counter_failed_selections: List[Set[Hashable]]
    ) -> None:
        """
        Mutates `selection`, `sequences`, and `failed_selections` in-place.

        Behavior summary (as agreed):
        - Always insert (t_new -> S_new) into `sequences`.
        - If `selection` is empty:
            * Build an initial selection by attempting progressive intersections
                in time order. If first pair has empty intersection, add those sequences
                themselves as separate seed selections. Continue processing remaining
                sequences using the same rules as below.
        - For a new sequence (t_new, S_new) with non-empty `selection`:
            * Compute intersections with every current selection set.
            * Ignore intersections that are exactly any set in `failed_selections`.
            * If exactly one non-empty intersection survives -> update that selection
                to the (possibly smaller) intersection and append t_new.
            * If >=2 selections have a **full hit** (intersection equals the selection),
                this is an OVERLAP:
                - Let overlap_core be the union of those fully-hit selection sets.
                - For each fully-hit selection (a "group"):
                    · Re-process ONLY that group's member sequences, subtracting
                        `overlap_core` from each sequence, using the same add/intersect
                        mechanics but scoped to that group.
                    · Then add back the group's own pre-overlap core to each refined set.
                - Replace the overlapped selections with the union of their refined results.
                - Add each group's core set into `failed_selections`.
            * If multiple partial hits (no full hits), or no hits at all:
                - Create a NEW selection = S_new with members [t_new].
        Notes:
        - A “full hit” means (S_new ∩ Sel_i) == Sel_i.
        - Partial hits are (non-empty) proper subsets of Sel_i.
        - Intersections that exactly match anything in `failed_selections` are ignored.
        - Selections are stored as [set_core, [timestamps]].
        """

        # ---- helpers ----
        def is_failed(core: Set[Hashable]) -> bool:
            return any(core == f for f in failed_selections)
        
        def is_counter(core: Set[Hashable]) -> bool:
            return any(core == f[0] for f in counter_selection)
        
        def is_selected(core: Set[Hashable]) -> bool:
            return any(core == f[0] for f in selection)

        def add_selection(core: Set[Hashable], times: List[Hashable]) -> None:
            if len(core) == 0:
                return
            # Coalesce if identical core already exists: just merge times
            for i, (c, ts) in enumerate(selection):
                if c == core:
                    # keep unique, ordered by encounter
                    existing = set(ts)
                    for t in times:
                        if t not in existing:
                            ts.append(t)
                            existing.add(t)
                    return
            selection.append([set(core), list(times)])

        def update_selection_at(idx: int, new_core: Set[Hashable], add_time: Hashable) -> None:
            """In here core is the intersection. New core is the intersection between a new sequence and existing selection"""
            core, ts = selection[idx]
            selection[idx][0] = set(new_core)
            if add_time not in ts:
                ts.append(add_time)

        def sort_times(ts_list: List[Hashable]) -> List[Hashable]:
            # Stable sort; assumes times comparable
            return sorted(ts_list)

        def largest_unique(sorted_desc):
            n = len(sorted_desc)
            for i, val in enumerate(sorted_desc):
                # check that it's not equal to the previous or next value
                if (i == 0 or val != sorted_desc[i-1]) and (i == n-1 or val != sorted_desc[i+1]):
                    return val
            return None

        def progressive_seed_from_times(sorted_times: List[Hashable], ignore_initial_failed = False) -> None:
            """
            Build initial selections when `selection` is empty.
            We try S1 ∩ S2, then intersect progressively with S3, S4, ...
            If the first pair is empty, seed with S1 and S2 as separate selections.
            When the running intersection becomes empty at step k, add S_k as a new selection
            and continue testing remaining sequences using the general new-sequence rule.
            """
            if not sorted_times:
                return 
            if len(sorted_times) == 1:
                add_selection(sequences[sorted_times[0]][0], [sorted_times[0]])
                return 

            t1, t2, *rest = sorted_times
            I = set(sequences[t1][0]) & set(sequences[t2][0])#Sequences contain (set(instances), dict{instance:instance time})
            #At initial ignore the possibility of having it as failed
            if I and not is_failed(I):
                add_selection(I, [t1, t2])
            else:
                add_selection(sequences[t1][0], [t1])
                add_selection(sequences[t2][0], [t2])

            if not rest:
                return 
            # Now process the remaining times one by one as if they were "new" arrivals,
            
            for t in rest:
                _process_new(t, sequences[t])

        def reprocess_group(group_core: Set[Hashable], group_times: List[Hashable], overlap_core: Set[Hashable]) -> List[List]:
            """
            Re-run discovery on ONLY the group's sequences, after removing overlap_core from each.
            Returns a list of refined selections (each as [set_core, [times]]) for this group.
            After discovery, add back the group's own core to each refined selection's core.
            """
            local_selections: List[List] = []  # [[set_core, [times]]]

            def local_add_or_update(t: Hashable, S: Set[Hashable]) -> None:
                # Attempt intersections with current local selections
                hits = []
                for i, (c, ts) in enumerate(local_selections):
                    inter = c & S
                    if inter:
                        hits.append((i, inter, c))

                if len(hits) == 1:
                    i, inter, _ = hits[0]
                    local_selections[i][0] = inter
                    if t not in local_selections[i][1]:
                        local_selections[i][1].append(t)
                elif len(hits) >= 2:
                    # Multiple partial hits inside the group resolution:
                    # Per your rule, create a NEW selection equal to S (broad) for the group.
                    local_selections.append([set(S), [t]])
                else:
                    # No hit -> new selection = S
                    if S:
                        local_selections.append([set(S), [t]])

            for t in sort_times(group_times):
                S = set(sequences[t]) - overlap_core
                if not S:
                    continue
                local_add_or_update(t, S)

            # Add back the group's own core to each refined selection
            for i in range(len(local_selections)):
                local_selections[i][0] = local_selections[i][0] | group_core

            return local_selections

        def resolve_overlap(overlap_indices: List[int], S_new: Set[Hashable], t_new: Hashable) -> None:
            """
            Incoming list of indexes are indexes of selection sets. It is allready be found that these equally weighting 
            selections (all full or all partial hits) are completed on the same moment of time. It has not been determined if these have a common intersection or not.

            Firstly take intersection with the given sequence and the first selection, then take the intersection with that and the next selection.
            If the intersection becomes set() then we know to seperate these to two or more.

            If there is only one intersection with all the selections given check if its marked as failed.
            If its not then use that one in place of all selections.
            If it is failed then redo all the selection times with out that intersection set to find more details
            """
            # Snapshot old cores/times for all overlapped groups
            old_groups = {i: (set(selection[i][0]), list(selection[i][1])) for i in overlap_indices}

            # Candidate AB = union of fully-hit selection cores
            overlap_core = set().union(*(selection[i][0] for i in overlap_indices))

            # Reprocess each group independently with overlap_core removed
            refined_by_idx: Dict[int, List[List]] = {}
            any_refined = False
            for i in overlap_indices:
                group_core, group_times = selection[i]
                refined = reprocess_group(group_core, group_times, overlap_core)#Try to find additional parts for selections to widen the groups
                if refined and not is_counter(refined):
                    refined_by_idx[i] = refined
                    any_refined = True
            #Assemble all times together
            total_times = []
            for i in overlap_indices:
                group_core, group_times = selection[i]
                total_times = total_times+group_times

            # Remove all old overlapped groups; we'll reinsert per-case
            for idx in sorted(overlap_indices, reverse=True):
                del selection[idx]

            if not any_refined:
                # CASE A: none could be refine

                #If the two groups do have overlap that is not allready failed
                if overlap_core and not is_failed(overlap_core):
                    if not is_selected(overlap_core):
                        add_selection(overlap_core,total_times+[t_new])
                        return
                elif not overlap_core:#There is no overlapping with groups
                    for i in overlap_indices:
                        group_core, group_times = old_groups[i]
                        refined = reprocess_group(set(), total_times, group_core)#Try to exclude groups core from all of the members
                        if refined and not is_counter(refined):
                            refined_by_idx[i] = refined
                            any_refined = True
                else:
                    for i in overlap_indices:
                        group_core, group_times = old_groups[i]
                        refined = reprocess_group(overlap_core, total_times, group_core)#Try to find additional parts for selections to widen the groups
                        if refined and not is_counter(refined):
                            refined_by_idx[i] = refined
                            any_refined = True
                # 1) Reinsert ALL old groups unchanged (no t_new added)
                #for i in overlap_indices:
                    #old_core, old_times = old_groups[i]
                    #add_selection(old_core, old_times)

                # 2) Add AB = union core as a NEW selection with [t_new], unless it would duplicate an existing core
                #if overlap_core:
                    #kept_cores = {frozenset(old_groups[i][0]) for i in overlap_indices}
                    #if frozenset(overlap_core) not in kept_cores:
                        #add_selection(overlap_core, [t_new])
                #return

            # CASE B: at least one refined
            # 1) Insert refined selections for refining groups, mark ONLY their old cores as failed
            for i, refined_list in refined_by_idx.items():
                for core, ts in refined_list:
                    # Ensure t_new is a member of these new/refined ones
                    add_selection(core, (ts if t_new in ts else ts + [t_new]))
                old_core, _ = old_groups[i]
                if old_core and not is_failed(old_core):#One core can be refined thus the old one is failed
                    failed_selections.append(set(old_core))

            # 2) Reinsert any non-refining groups unchanged (no t_new added)
            non_refining = [i for i in overlap_indices if i not in refined_by_idx]
            for i in non_refining:
                old_core, old_times = old_groups[i]
                add_selection(old_core, old_times)

        def _process_new(t_in: Hashable, S_in: Set[Hashable]) -> None:
            """
            Apply the general "new sequence" logic.
            """
            #If there is no selection create one. Is a fall back  
            if not selection:
                # If still empty, seed with the incoming sequence
                add_selection(S_in[0], [t_in])
                return

            # Compute intersections with each current selections
            non_empty_hits: List[Tuple[int, Set[Hashable], bool,int]] = []  # (idx, inter, is_full_hit,timestamp of last set item)
            for i, (core, ts) in enumerate(selection):

                #This is the intersection between sequence and one selection
                inter = core & S_in[0]

                #If no intersection. Then it cant be with this
                if not inter:
                    continue
                
                #Find witch set item came last and at what index to find the most recent one
                #Done by finding indexes of set items in the sequence
                inter_timestamps = [S_in[1][item] for item in inter if item in S_in[1]]
                #inter_timestamps = inter_timestamps.sort(reverse=True)
                inter_timestamps.sort(reverse=True)
                #last_time = largest_unique(inter_timestamps)#Return none if there isnt one unique time with as high of a timestamp as possible

                if not inter_timestamps:
                    continue
                
                #If the intersection is not deemed failed
                if inter and not is_failed(inter):
                    is_full = (inter == core)#Check for full matches
                    last_time = inter_timestamps[0]
                    #Append the selection index, intersection with it, boolean was it exactly the same and the right most index of the intersection in the selection
                    non_empty_hits.append((i, inter, is_full,last_time))

            #No selection matches the sequence
            if not non_empty_hits:
                # No hit -> create a new selection equals S_in
                add_selection(S_in[0], [t_in])
                return
            
            # If exactly one hit (full or partial) survives and not failed -> update that selection
            #In this case its known that the intersection cant be included with any other selection
            if len(non_empty_hits) == 1:
                i, inter, _,_ = non_empty_hits[0]
                update_selection_at(i, inter, t_in)
                return
            
            #Order all intersections between the new sequence and existing selections first with full hits to front and then order so that newest completion in time is first
            non_empty_hits.sort(key=lambda x: (not x[2], -x[3]))#sorted(non_empty_hits, key=lambda x: (x[2], x[3]), reverse=True)
            
           
            #If [0] and [1] are both full or partial and the completion times are the same
            if non_empty_hits[0][2] == non_empty_hits[1][2] and non_empty_hits[0][3] == non_empty_hits[1][3]:
                #Solve for overlapp
                #Before solving for overlapp check do [2],[3],... also fit the description of being full or partial and having the same times if there are more
                assembled_times = selection[non_empty_hits[0][0]][1]#Take the times of the first selection item maching
                for sorted in non_empty_hits[1:]:#Go through the rest of the hits
                    if non_empty_hits[0][2] == sorted[2] and non_empty_hits[0][3] == sorted[3]:#If its still full or partial as the first and shares the time
                        assembled_times = assembled_times + selection[sorted[0]][1]#Group up the times
                    else:
                        break
                
                progressive_seed_from_times(random.shuffle(assembled_times))
            else:
                i_best, inter_best, is_full_best, rightmost_best = non_empty_hits[0] 
                update_selection_at(i_best, inter_best, t_in)
                return
          

        #This is only called when there allready exist two or more sequences.

        
        # ---- main flow ----
        # 1) Insert the new sequence into `sequences`. 
        #Existing sequences are self filtered items in a dictionary where key is the event time and items are (set(instances),dict{instance:time of instance})
        #When this gets called for deactivation the new sequence is not filtered
        if type == 1:
            S_new = S_new_un_filtered
        else:#If this event is deactivation the sequence is unfiltered
            rule_key = self.make_ruletuple(self.rules)
            key = (self.labels, rule_key)
            timing_dict = S_new_un_filtered[1]
            current_set = S_new_un_filtered[0]

            #Thus check if this sequence contains activation of this pattern
            if key in timing_dict:
                v0 = timing_dict[key]#If it contains this is the largest time of that event

                # step 1: collect keys with larger event times and are not of same label
                larger_keys = {k for k, v in timing_dict.items() if v > v0 and k[0] != self.labels}

                
                if larger_keys:#If something remains keep it after filtering
                    # step 2: keep only intersection with current_set
                    filtered_set = current_set & larger_keys
                    filtered_dict = {k: v for k, v in timing_dict.items() if k[0] in larger_keys}
                    
                    S_new = (filtered_set, filtered_dict)
                else:#deactivation is unsolvable if nothing found
                    return
            else:#If it does not contain a activation all is good
                #Remove all items whose key[0] == self.labels
                filtered_set = {k for k in current_set if k[0] != self.labels}
                filtered_dict = {k: v for k, v in timing_dict.items() if k[0] != self.labels}
                S_new = (filtered_set, filtered_dict)


        sequences[t_new] = S_new

        #Go through the conditions that have been discovered
        indexes_of_failed_selection = []#List index of selections that are detected to be failed
        times_of_failed_selection = []#List of sequence times that belong to the failed selections

        #Selection condition can become failed if its the same as one in its counterpart (activation deactivation)
        for i,(condition, times) in enumerate(selection):
            if is_counter(condition):#Is this selection in the counter selections
                indexes_of_failed_selection.append(i)#Has appeared as counter event conditon so store this index
                failed_selections.append(condition)#Mark both as failed
                counter_failed_selections.append(condition)
                times_of_failed_selection = times_of_failed_selection+times
            elif condition in failed_selections:#This selection has been marked as failed by the counter
                indexes_of_failed_selection.append(i)#Has appeared as counter event conditon so store this index
                times_of_failed_selection = times_of_failed_selection+times

        #Remove indexes that are deemed failed
        for idx in sorted(indexes_of_failed_selection, reverse=True):
           selection.pop(idx)

        # 2) If selection is empty, try to build it from existing sequences in time order
        if not selection:
            times_sorted = sort_times(list(sequences.keys()))
            progressive_seed_from_times(times_sorted)
            return
        
        elif times_of_failed_selection:#Some selections marked as failed. F
            progressive_seed_from_times(times_of_failed_selection)
            

        # 3) Otherwise, process the new sequence against current selections
        _process_new(t_new, S_new)


        #Next go through if there has formed some overlapp and count the times covered
        #self.episodic_mem.self.instance_buffer[time] = existing_instances# is a dict with label:[instance, Value,current_rules]
        #Ofter this check if selection groups can be combined


    

    
    







            
            
            
           



    
