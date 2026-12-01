from collections.abc import Iterable
from collections import defaultdict
import numpy as np
from typing import List, Union, Dict, Any
import uuid
import copy
import json
import random
#typelabel tarttee funktion joka antaa tiedon mitä mikäkin sisältää
   
class TypeLabel:
    def __init__(self, *components):
        self.labels = []     # Names of labels (e.g., position, value)
        self.values = []     # Corresponding values (can be lists or single values)
        self.meta = []       # Optional: to hold fixed/global metadata
        self.alignment = {}
        self._parse_components(components)

    def measureStimulus(self, observation):
        """
        Measures the stimulus value of a observation
        its a sum of differences divided by the amount of components
        """
        #Get the values of the map layer
        
        data = self.alignment.keys()
        
        #Flat list of align keys and track values
        a_list = observation.getflat("position")#Flat list of values used to align by
        t_list = observation.getflat("value")#Flat list of values that are tracked
        

        # Normalize: If align is a single value, wrap it into a list.
        a_list = a_list if isinstance(a_list, list) else [a_list]

        # Normalize: Same for tracked values
        t_list = t_list if isinstance(t_list, list) else [t_list]

        component_stimulus = 0#Sum together all individual components measured stimulus
        component_counts = 0
        
        # Loop through each individual component (e.g., one position or one source) in the compared observation
        for j, a_comp in enumerate(a_list):
            #Get the key of the compared observation for this position
            key = tuple(a_comp) if isinstance(a_comp, (list, tuple)) else (a_comp,)
                
            # Get corresponding tracked value of this key from the observation
            # If t_list is shorter than a_list, default to the first tracked value
            track_val = t_list[j] if j < len(t_list) else t_list[0]
            
            if key in data:#Coordinate has a value
                #coordinates.remove(key)
                #print("Key is in observation")
                known_position = self[key]#Value in this observation
                #print(known_position)
                if known_position != 0 and track_val != 0:
                    component_stimulus += abs(known_position-track_val)/abs(track_val)
                    component_counts += 1
                
                elif track_val != 0:
                    component_stimulus += abs(track_val)
                    component_counts += 1
                elif known_position != 0:
                    component_stimulus += abs(known_position)
                    component_counts += 1
                

            elif track_val > 0:#Coordinate has no value in the map but is on the map
                #print("Key not in observation")
                #Stimulus is the size of the value
                component_stimulus += track_val
                component_counts += 1
        
        return component_stimulus/component_counts
    
    def set_align_label(self):
        
        if "position" in self.labels:
            index = self.labels.index("position")
            X = self.values[index][0]#X goes column vise
            Y =self.values[index][1]#Y goes row wise
            shape = X.shape#Rows,columns
            #print(f"Shape of X in created label {shape}")
            #print(f"X row {X[0,:]} Y column {Y[:,0]}")
            for i in range(shape[0]):#Loop through Y indexes rows
                #print(i)
                for j in range(shape[1]):#Loop through x indexes columns
                    #print("Alignment key creation ")
                    #print(i)
                    #print(j)
                    x = X[i,j]
                    y = Y[i,j]
                    #print(tuple((x,y)))
                    self.alignment[tuple((x,y))] = [i,j]
        else:
            index = self.labels.index("source")
            sources = self.values[index]
            for i,sour in enumerate(sources):
                self.alignment[sour] = i

                #for colum
            
        #values = 
        #self.alignment = 

    def _parse_components(self, components):
        """Initialize labels and values from components like [label, values]"""
        for comp in components:
            if isinstance(comp, list) and len(comp) == 2:
                label, value = comp
                self.labels.append(label)#A string for the given set of values
                self.values.append(value)#Arrays
            else:
                self.labels.append(comp)
                self.values.append(None)
        #print(self.values[4].type)

        
        self.set_align_label()

    def add_label(self, label, value):
        """Add a new label-value pair after creation"""
        self.labels.append(label)
        self.values.append(value)

    def modify_label(self, label, new_value):
        """Modify an existing label's value"""
        if label in self.labels:
            idx = self.labels.index(label)
            self.values[idx] = new_value
        else:
            raise ValueError(f"Label '{label}' not found.")

    @property
    def type(self):
        """Returns a string representation of the label hierarchy"""
        return "-".join([str(v) for v in self.labels if isinstance(v, str)])

    def _flatten_values(self):
        """Flatten nested structures for tuple unpacking"""
        flat = []
        for val,lab in zip(self.values,self.labels):
            if val is not None:
                
                if lab == "position":
                    flat.append(val[0])
                    flat.append(val[1])
                    #print(val[0])
                else:
                    flat.append(val)
            
        return tuple(flat)

    def __iter__(self):
        """Unpacking support like x, y, v = S"""
        return iter(self._flatten_values())

    def __getitem__(self, key):
        """Access by index or by component values by key field[key]. One specific value with coordinates."""
        if key not in self.alignment:
            return None
        index = self.labels.index("value")
        #print(self.values[index].shape)
        #print(self.alignment[key])
        i,j = self.alignment[key]
        return self.values[index][i,j]
    
    def __setitem__(self, key, newvalue):
        '''Set value of component using key field[key]= value'''
        if key in self.alignment:
            
            index = self.labels.index("value")
            #print("In set item")
            #print(key)
            #print(self.alignment[key])
            i,j =self.alignment[key]
            self.values[index][i,j]=newvalue

    def getnonflat(self, label):
        """
        Returns the values with given part of label
        """
        index = self.labels.index(label)
        return self.values[index]

    def getcontent(self):
        '''Returns a list of labels and values if there are for example SM,vision,wall,[position,[]],....'''
        result = []
        for label in self.labels:
            value = self.getflat(label)
            if value != [None]:
                result.append([label,value])
            else:
                result.append(label)
        return result

    def getflat(self, label):
        """
        Flattens the label's values into a list of scalars or scalar tuples.

        Handles:
        - Single arrays/lists ➝ [a, b, c]
        - List of arrays ➝ [(a1, b1), (a2, b2), ...]
        - Nested combinations with NumPy arrays
        """
        index = self.labels.index(label)
        structured = self.values[index]

        # Convert nested list of arrays into element-wise tuples
        # Example: [[array([1,2]), array([3,4])]] → [(1,3), (2,4)]
        if isinstance(structured, list):
            # If structured looks like [[array(), array()], ...]
            try:
                # Case: structured is like [[array1, array2], ...]
                if all(isinstance(x, (list, tuple)) and all(isinstance(i, (np.ndarray, list)) for i in x) for x in structured):
                    flattened = []
                    for pair in structured:
                        arrays = [np.array(a).flatten() for a in pair]
                        zipped = zip(*arrays)
                        flattened.extend(tuple(z) for z in zipped)
                    return flattened

                # Case: list of arrays: [array1, array2]
                if all(isinstance(x, (np.ndarray, list)) for x in structured):
                    arrays = [np.array(x).flatten() for x in structured]
                    return [tuple(e) for e in zip(*arrays)]

            except Exception as e:
                raise ValueError(f"Failed to flatten label '{label}': {e}")

        # Handle basic list or numpy array
        if isinstance(structured, (np.ndarray, list)):
            return list(np.array(structured).flatten())

        # Scalar fallback
        return [structured]

    def _infer_length(self):
        """Infer maximum length of label components for indexing"""
        lengths = [len(v) for v in self.values if isinstance(v, list)]
        return range(max(lengths) if lengths else 0)

    def __repr__(self):
        return f"<TypeLabel: {self.type} | Labels: {self.labels}>"

class LabeledScalar:
    def __init__(self, value, label):
        self.value = value
        self.label = label

    def __repr__(self):
        return repr(self.value)
    def __getitem__(self):
        return self.value
        # Arithmetic operators return native scalars
    def __add__(self, other): return self.value + (other.value if isinstance(other, LabeledScalar) else other)
    def __radd__(self, other): return (other.value if isinstance(other, LabeledScalar) else other) + self.value
    def __sub__(self, other): return self.value - (other.value if isinstance(other, LabeledScalar) else other)
    def __rsub__(self, other): return (other.value if isinstance(other, LabeledScalar) else other) - self.value
    def __mul__(self, other): return self.value * (other.value if isinstance(other, LabeledScalar) else other)
    def __rmul__(self, other): return (other.value if isinstance(other, LabeledScalar) else other) * self.value
    def __truediv__(self, other): return self.value / (other.value if isinstance(other, LabeledScalar) else other)
    def __rtruediv__(self, other): return (other.value if isinstance(other, LabeledScalar) else other) / self.value

    def __eq__(self, other): return self.value == (other.value if isinstance(other, LabeledScalar) else other)
    def __gt__(self,other): return self.value > (other.value if isinstance(other, LabeledScalar) else other)

    def __pow__(self, other): return self.value ** (other.value if isinstance(other, LabeledScalar) else other)
    def __rpow__(self, other): return (other.value if isinstance(other, LabeledScalar) else other) ** self.value




class CognitiveMap:
    def __init__(self, span: int, tolerance: float, decay: float, layers: list):
        """
        Initialize the CognitiveMap.

        Parameters:
        - span (int): Max number of iterations data is kept
        - tolerance (float): Minimum valid value
        - decay (float): Decay per iteration (e.g., 0.9)
        - layers (list): List of dicts defining layers with keys:
            align, track, handling, multiplier (optional), dimensionality
        """
        self.span = span
        self.tolerance = tolerance
        self.decay = decay
        self.iteration = 0
        self.layers = []
        self.spacing = 0.5
        for layer in layers:
            self._init_layer(layer)
        self.recent_visuals = {}#Dictionary (x,y):z where all vision observations are summed coordinate vise
        
   

    def _init_layer(self, config):
        """
        Internal: setup a single layer dict.
        """
        layer_data = {
            "align": config["align"],
            "track": config["track"],
            #"handling": config["handling"],
            "dimensionality": config["dimensionality"],
            "multiplier": config.get("multiplier"),
            "data": dict() if config["handling"] == "max" else defaultdict(list)
        }
        self.layers.append(layer_data)#Main layer
        #For recent ones
        layer_data = {
            "align": config["align"],
            "track": config["track"],
            #"handling": config["handling"],
            "dimensionality": config["dimensionality"],
            "multiplier": config.get("multiplier"),
            "data": dict() #Data hold values using align type keys
        }
        self.layers.append(layer_data)#Atractors
        self.layers.append(layer_data)#Both combined
        self.layers.append(layer_data)#Rebellors

    def _decay_value(self, value, steps):
        return value * (self.decay ** steps)
    
    def currently_visible(self):

        coordinates = self.recent_visuals.keys()
        X, Y = zip(*coordinates)
        Z = self.recent_visuals.values()
        return X,Y,Z

    def experience(self, inputs,layer_id,handling,iterate =0):
        """
        Ingests new sensory experiences into the CognitiveMap layers.

        Parameters:
        - *args: One argument per layer (in order), each being either:
            a) A single TypeLabel
            b) A list of TypeLabel instances
            so *args = [data for layer 0, data for layer 1, ...]

        Functionality:
        - Each TypeLabel contains structured label-value mappings.
        - For each layer:
            • It finds the values for 'align', 'track', and (optionally) 'multiplier'.
            • Decomposes these into individual components (e.g., per-position).
            • Applies decay logic and integrates each component based on the
            layer's handling method ("max" or "sum").
        - Increments iteration counter after each call.
        """
        # Increment internal counter for time tracking
        self.iteration += iterate

        self.recent_visuals = {}
        # was originally a loop
        if True:
            #id 1 self.layers.append(layer_data)#Atractors
            #id 2 self.layers.append(layer_data)#Both combined
            #id 3 self.layers.append(layer_data)#Rebellors
            layer = self.layers[layer_id]#Get the layer data and parameters
            data = layer["data"]  # Dictionary storing internal memory for the layer. Align data as key for track data
            align = layer["align"]  # Label name to align by (e.g., "position")
            track = layer["track"]  # Label name to track (e.g., "value")
            multiplier_key = layer.get("multiplier")  # Optional multiplier term. This is the key in witch the role of a observation is defined
            #handling = layer["handling"]  # 'max' or 'sum'

            atract_data = {}
            combine_data = {}
            rebel_data = {}
            
            # Normalize to list to simplify iteration logic
            if not isinstance(inputs, list):
                inputs = [inputs]

            # Iterate through each TypeLabel in the list of current layers new data
            for label in inputs:
                input_label = label.type
                input_role = None
                if 'role' in input_label:
                    role_inx = label.labels.index('role')
                    input_role = label.values[role_inx]
                a_list = label.getflat(align)#Flat list of values used to align by
                t_list = label.getflat(track)#Flat list of values that are tracked
                
                #print(a_list)
                weight = 1.0
                # By default, each observation has a multiplier of 1.0
                if 'weight' in input_label:
                    inx = label.labels.index('weight')
                    weight = label.values[inx]

                # If the layer defines a 'multiplier' label (e.g., "role"), extract it
                if multiplier_key:#Get the label of what is used to define the role
                    m_idx = label.labels.index(multiplier_key)
                    mul = label.values[m_idx]  # Could be scalar or list like [2, 3]

                # Normalize: If align is a single value, wrap it into a list.
                a_list = a_list if isinstance(a_list, list) else [a_list]#This means for example x,y that the value z is aligned by

                # Normalize: Same for tracked values
                t_list = t_list if isinstance(t_list, list) else [t_list]#This is the z value

                # Loop through each individual component (e.g., one position or one source) from input data
                for j, a_comp in enumerate(a_list):
                    # Normalize: make sure a_comp is a tuple so it can be used as a key
                    key = tuple(a_comp) if isinstance(a_comp, (list, tuple)) else (a_comp,)#Contains a_list items basicly (x,y)
                    #print("Experience input")
                    #print(key)
                    
                    # Get corresponding tracked value
                    # If t_list is shorter than a_list, default to the first tracked value
                    track_val = t_list[j] if j < len(t_list) else t_list[0]
                    track_val *= weight
                
                    # If the decayed value is below the tolerance, skip storing it
                    if track_val < self.tolerance:
                        continue
                    
                    if input_role == -1:#Is atractor
                        #Take the current value for this position default to 0 if this is a new one
                        atract_value = atract_data.get(key,0)
                        #Add the tracked value to it
                        atract_data[key] = atract_value-track_val
                        combined_value = combine_data.get(key,0)
                        combine_data[key] = combined_value-track_val
                    else:#Is rebellor
                        combined_value = combine_data.get(key,0)
                        combine_data[key] = combined_value+track_val
                        rebel_value = rebel_data.get(key,0)
                        rebel_data[key] = rebel_value+track_val
                
                    # ========== MAX HANDLING ========== #
                    if handling == "max":
                        # If this key (e.g., position or source) is already known
                        if key in data:#Known position
                            known_position = data[key]#Dictionary containing rebellers and atractors
                            
                            if input_role in known_position:#Contains this role
                                    #Decay the current value
                                V,I = known_position[input_role]
                                val = self._filter_and_decay(V,I,1)#Decay the value before summing
                                    
                                if val == 0 or track_val >= V.value:
                                        #LabeledScalar(track_val,input_label)
                                    known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                    data[key] = known_position
                            else:#Position known but does not contain atractor or rebellor
                                known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                data[key] = known_position 

                        else:#New position
                            
                            new_data = {}#New dictionary for this position
                            new_data[input_role] = (LabeledScalar(track_val,input_label), self.iteration)#Input the data
                            data[key] = new_data

                    # ========== SUM HANDLING ========== #
                    elif handling == "sum":
                        #When summing each position (data[key]) is to be a dictionary
                        #this dictionary should contain two entries based on mul. Thus it would contain rebellers and atractors
                        #Check if the dictionary contains a suitaple mul key
                       
                       
                        if key in data:#Known position
                            known_position = data[key]#Dictionary containing rebellers and atractors
                            if input_role in known_position:#Contains this role
                                #Decay the current value
                                V,I = known_position[input_role]
                                old_label = V.label
                                val = self._filter_and_decay(V,I,1)#Decay the value before summing
                                if val != 0:
                                    new_val = track_val+val#Used to be divided by 2
                                    if input_label in old_label:#Sum up if the labels match.
                                        #Label remains
                                        known_position[input_role]= (LabeledScalar(new_val,input_label), self.iteration)
                                        data[key] = known_position
                                    elif track_val > V.value:#Else largest one wins
                                        known_position[input_role]= (LabeledScalar(new_val,input_label+old_label), self.iteration)
                                        data[key] = known_position
                                else:#Old value has decayd
                                    known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                    data[key] = known_position
                            else:#Position known but does not contain atractor or rebellor
                                known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                data[key] = known_position

                        else:#New position
                            new_data = {}#New dictionary for this position
                            new_data[input_role] = (LabeledScalar(track_val,input_label), self.iteration)#Input the data
                            data[key] = new_data
                    elif handling == "average":
                        #When summing each position (data[key]) is to be a dictionary
                        #this dictionary should contain two entries based on mul. Thus it would contain rebellers and atractors
                        #Check if the dictionary contains a suitaple mul key
                       

                        if key in data:#Known position
                            known_position = data[key]#Dictionary containing rebellers and atractors
                            if input_role in known_position:#Contains this role
                                #Decay the current value
                                V,I = known_position[input_role]
                                old_label = V.label
                                val = self._filter_and_decay(V,I,1)#Decay the value before summing
                                if val != 0:
                                    if input_label in old_label:#Average if the labels match.
                                        new_val = (track_val+V)/2
                                        
                                        known_position[input_role]= (LabeledScalar(new_val,input_label), self.iteration)
                                        data[key] = known_position
                                    elif track_val > V.value:#Else largest one wins
                                        known_position[input_role]= (LabeledScalar(track_val,input_label+old_label), self.iteration)
                                        data[key] = known_position
                                else:#Old value has decayd
                                    known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                    data[key] = known_position
                            else:#Position known but does not contain atractor or rebellor
                                known_position[input_role]= (LabeledScalar(track_val,input_label), self.iteration)
                                data[key] = known_position

                        else:#New position
                            new_data = {}#New dictionary for this position
                            new_data[input_role] = (LabeledScalar(track_val,input_label), self.iteration)#Input the data
                            data[key] = new_data

            #Set the the recent layer dictionaries to data of each layer
            
            if atract_data:
                atractor_max = max(atract_data.values(), key=abs)
                self.layers[1]["data"]= {k: v / atractor_max for k, v in atract_data.items()}
            else:
                self.layers[1]["data"] = {}
            if combine_data:
                combined_max =  max(combine_data.values(), key=abs)    
                self.layers[2]["data"]={k: v / combined_max for k, v in combine_data.items()}
            else:
                self.layers[2]["data"]= {}
            if rebel_data:
                rebellor_max = max(rebel_data.values(), key=abs)
                self.layers[3]["data"]={k: v / rebellor_max for k, v in rebel_data.items()}
            else:
                self.layers[3]["data"]={}


    def measureStimulus(self, observation, layer_id):
        """
        Measures the stimulus value of a observation
        its a sum of differences divided by the amount of components
        """
        #Get the values of the map layer
        layer = self.layers[layer_id]#Get the layer data and parameters. Layer 0 is the main one layer 1 is recent atractors, layer 2 is recent rebellors layer 3 is recent both
        data = layer["data"]  # Dictionary storing internal memory for the layer
        align = layer["align"]  # Label name to align by (e.g., "position")
        track = layer["track"]  # Label name to track (e.g., "value")

        #Get the coordinate range of this layer
        coordinates = data.keys()

        observation_label = observation.type#Get the type layer of the observation
        #Flat list of align keys and track values
        a_list = observation.getflat(align)#Flat list of values used to align by
        t_list = observation.getflat(track)#Flat list of values that are tracked
        

        # Normalize: If align is a single value, wrap it into a list.
        a_list = a_list if isinstance(a_list, list) else [a_list]

        # Normalize: Same for tracked values
        t_list = t_list if isinstance(t_list, list) else [t_list]

        component_stimulus = 0#Sum together all individual components measured stimulus
        component_counts = 0
        
        
        # Loop through each individual component (e.g., one position or one source) in the compared observation
        for j, a_comp in enumerate(a_list):
            #Get the key of the compared observation for this position
            key = tuple(a_comp) if isinstance(a_comp, (list, tuple)) else (a_comp,)
                
            # Get corresponding tracked value of this key from the observation
            # If t_list is shorter than a_list, default to the first tracked value
            track_val = t_list[j] if j < len(t_list) else t_list[0]
                
            # If the value is under the tolerance its equal to 0
            if track_val < self.tolerance:
                track_val = 0
            
            if key in data:#Coordinate has a value in the map
                #coordinates.remove(key)
                known_position = data[key]#Dictionary containing rebellers and atractors

                if isinstance(known_position, dict):#If its a dictionary it contains roles
                    known_roles = list(known_position.keys())#Get the keys that exist at this location on the map
                 
                    total_value = 0#Full action potential value of the map position

                    
                    for role in known_roles:#Coordinate has a value in the map. Check roles
                        V,I = known_position[role]
                        
                        val = self._filter_and_decay(V,I,1)#Decay the value that is on the map
                        if val == 0:#Old value decayed
                            known_position.pop(role)
                            data[key] = known_position
                        else:
                            total_value += val*role
                    if not known_position:#All values decayed
                            #Remove the position from data 
                        data.pop(key)
                        if track_val != 0:#If the observation has any value when the old values have decayed
                            component_stimulus += abs(track_val)
                            component_counts += 1
                        
                    else:#Old values not decayd and the label has been seen
                      
                        if track_val != 0 and total_value != 0: 
                            component_stimulus += abs(total_value-track_val)/abs(track_val)
                            component_counts += 1
                        elif track_val != 0:
                            component_stimulus += abs(track_val)
                            component_counts += 1
                        elif total_value != 0:
                            component_stimulus += abs(total_value)
                            component_counts += 1

            elif track_val != 0:#Coordinate has no value in the map but is on the map
                #Stimulus is the size of the value
                component_stimulus += abs(track_val)
                component_counts += 1
        if component_counts == 0:
            return 0
        else:
            return component_stimulus/component_counts
                    
 

    def _filter_and_decay(self, value, time, mul):
        age = self.iteration - time
        decayed = self._decay_value(value, age)
        result = decayed * mul
        if age > self.span or decayed <= self.tolerance:
            return 0
        else:
            return result
        

    def get_layer(self, layer_index,handling, type_label=None):
        """
        Retrieve full or partial layer values.

        Parameters:
        - layer_index: index of the layer
        - type_label: optional TypeLabel object defining a subregion

        Returns:
        - (X, Y, Z): for 2D aligned 'max' layers (spatial map)
        - 2D array: for 'sum' layers [[value, decay], ...]
        in dual case return X,Y and Z for both atractive and rebelling
        """
        layer = self.layers[layer_index]#Get the specified layer 
        data = layer["data"]#Dictionary containing value, iteration and multiplier for each key (x,y)
        #print(data.keys())
        #handling = layer["handling"]#Handling keyword of the layer
        align_label = layer["align"]#Alignment label of the layer
        
        #Local frame
        if type_label is not None:
            #print("Partial map")
            #Tee funktio jolla saadaan vain X ja Y tai jokin muu vastaava hommeli 
            #X,Y,Z= type_label#Get the data out of the search term
            #print(args)
            X,Y = type_label.getnonflat("position")
            #print(f"In cognitive map get layer the given X row {X}")
            Z = np.zeros_like(X)
            #Z = np.full_like(X, 0, dtype=object)
            #Z += 0.5
            
            map_image = TypeLabel("map", "episode","local", ["position", [X,Y]], ["value", Z])

           
            
            a_list = [t for t in map_image.getflat(align_label) if t in data.keys()]#Get all positions in this part frame that are included in the map currently
            
            #print("Part frame")
        else:#Whole frame
            #print("Whole map")
            coordinates = data.keys()
            #print(coordinates)
            if not coordinates:
                return None
            # Unzip the pairs
            first_vals, second_vals = zip(*coordinates)
            #print("Whole frame")
            # Get min and max
            min_x = min(first_vals)
            max_x = max(first_vals)
            min_y = min(second_vals)
            max_y = max(second_vals)
            # Create coordinate ranges with spacing
            x_vals = np.arange(min_x, max_x + self.spacing, self.spacing)
            y_vals = np.arange(min_y, max_y + self.spacing, self.spacing)
    
            X, Y = np.meshgrid(x_vals, y_vals, indexing="ij")#X indexes are row wise so needs to be transposed
            X = X.T
            Y = Y.T
           
            Z = np.zeros_like(X)
            #Z = np.full_like(X, 0, dtype=object)
            #Z += 0.5
            #print(f"x {min_x} {max_x} y {min_y} {max_y}")
            

            map_image = TypeLabel("map", "episode","full", ["position", [X,Y]], ["value", Z])

            
            
            a_list = list(coordinates)#Create list of possible keys
        if layer_index != 0:
            for postition in a_list:
                map_image[postition] = data[postition]
            return map_image

        if handling == "max" or handling == "sum" or handling == "average":
            for alignment in a_list:
                known_positions = data[alignment] #a dictionary for this position key 1: (value, iteration) and or -1: (value, iteration)
                result_val = 0
                #Loop through keys of this dictionary (contains -1 and 1 keys)
                if 1 in known_positions:
                    v,t = known_positions[1]
                    val = self._filter_and_decay(v,t,1)#To get the current value for both keys if both keys exist
                    #Check if the value is with in tolerance and remove if needed
                    if val == 0:
                        known_positions.pop(1)
                    else:
                        result_val += val
                    #If not removed add to result_val
                
                if -1 in known_positions:
                    v,t = known_positions[-1]
                    val = self._filter_and_decay(v,t,1)#To get the current value for both keys if both keys exist
                    #Check if the value is with in tolerance and remove if needed
                    if val == 0:
                        known_positions.pop(-1)
                    else:
                        result_val -= val#*0.1
                    #If not removed add to result_val
                
                if not known_positions:#All content removed
                    #Remove the position from data 
                    data.pop(alignment)
                else:#Still contains values add to the map image the sum of atractors and rebellors
                    map_image[alignment] = result_val
            #X,Y,Z = map_image
            #print(np.sum(Z))
            return map_image#X, Y, Z
        

    def __repr__(self):
        return f"<CognitiveMap: span={self.span}, decay={self.decay}, layers={len(self.layers)}>"   


class DesireController:
    def __init__(self,
                 sigma=3.0,
                 beta=1.5,
                 lambda_tan=0.4,
                 r_thr=0.2,
                 gamma=2.5,
                 eps_on=0.12,
                 eps_off=0.08,
                 alpha_look=0.7,
                 eta_ang=0.3,
                 eta_amp=0.6,
                 obstacle_inflate=0.0):
        self.sigma = sigma
        self.beta = beta
        self.lambda_tan = lambda_tan
        self.r_thr = r_thr
        self.gamma = gamma
        self.eps_on = eps_on
        self.eps_off = eps_off
        self.alpha_look = alpha_look
        self.eta_ang = eta_ang
        self.eta_amp = eta_amp
        self.obstacle_inflate = obstacle_inflate

        self.prev_move_dir = None
        self.prev_look_dir = None
        self.prev_amp = 0.0
        self.moving = False
    # sigma: distance falloff (m). Sets how far the agent “feels” the field.
    #   Smaller  → reacts to nearby cells, sharper / more local behavior.
    #   Larger   → smoother / more global, slower to react.
    #   Try: 1.0–1.5 m (≈ 2–3 cells). Hallways may like ~1.2–1.8; open rooms ~1.0–1.3.

    # beta: salience squash (unitless) applied as tanh(beta * |z|).
    #   Higher   → saturates |z| toward 1 faster → stronger pushes/pulls, more decisive.
    #   Lower    → gentler contrast, less impulsive.
    #   Try: 1.5–2.5. Raise if it feels indecisive; lower if it overreacts to hot spots.

    # lambda_tan: tangential slip gain along obstacles (unitless).
    #   Higher   → slides along walls/corners more (helps corner escapes).
    #   Too high → hugs walls/excessive skimming.
    #   Try: 0.3–0.6 (tight/hallway near 0.5–0.6; open ~0.25–0.35).

    # r_thr: slip activation threshold on repulsion norm (unitless, in same scale as A/R).
    #   Lower    → slip kicks in sooner (good in clutter), but can cause wall-following.
    #   Higher   → slip only near very strong obstacles (more direct paths in open space).
    #   Try: 0.15–0.35 (tight ~0.2; open ~0.35).

    # gamma: movement amplitude gain (unitless).
    #   Scales desire magnitude to [0,1] after thresholds.
    #   Higher   → stronger/faster motion when motivated.
    #   Lower    → more subdued speeds.
    #   Try: 1.5–3.0 (you set 2.5 → fairly snappy).

    # eps_on / eps_off: start/stop thresholds on desire magnitude m (unitless).
    #   eps_on   → must exceed this to start moving.
    #   eps_off  → falls below this to stop (keep eps_off < eps_on to avoid chatter).
    #   Raise eps_on (or widen the gap) to “stay put” more easily.
    #   Typical: eps_on 0.10–0.15, eps_off 0.06–0.10 (you’re at 0.12/0.08).

    # alpha_look: blend between where you’re going vs. interesting stuff (unitless).
    #   1.0      → gaze aligns with motion.
    #   0.0      → gaze driven only by salience/unknown/opening.
    #   Try: 0.6–0.85. Lower to “look around” more while moving; higher to lock gaze forward.

    # eta_ang: angular smoothing rate for headings (0..1).
    #   Higher   → turns faster (less smoothing).
    #   Lower    → smoother/slower turns.
    #   Try: 0.25–0.6 (you’re at 0.3 → moderate smoothing).

    # eta_amp: temporal smoothing rate for movement amplitude (0..1).
    #   Higher   → amplitude responds faster to m (snappier starts/stops).
    #   Lower    → slower, more damped acceleration.
    #   Try: 0.5–0.9 (you’re at 0.6 → fairly responsive).

    # obstacle_inflate: obstacle “inflation” length scale (m). 0 disables.
    #   >0       → near obstacles feel stronger via exp(-d / obstacle_inflate).
    #   Larger   → keeps more clearance, prevents corner pinning; too large narrows passages.
    #   Try: 0.8–1.5 m in tight/hallways; keep 0 in open rooms (you currently use 0.0).    

    @staticmethod
    def _angle_of(v):
        return (np.degrees(np.arctan2(v[1], v[0])) + 360.0) % 360.0

    @staticmethod
    def _wrap_delta_deg(delta):
        if delta > 180:  delta -= 360
        if delta < -180: delta += 360
        return delta

    def _smooth_angle(self, prev_deg, target_deg, eta):
        if prev_deg is None:
            return target_deg
        delta = self._wrap_delta_deg(target_deg - prev_deg)
        return (prev_deg + eta * delta) % 360.0

    def _classify_context(self, d_v, z_s, ux, uy, base_sigma):
        """
        Returns (context, stats) where context in {"tight","hallway","open"}
        stats: dict with keys we might want (rep_density, mean_rep_d, anisotropy)
        """
        # --- Measure the local neighborhood using a Gaussian weight ---
        # d_v: 1D array of distances (meters) for all valid samples
        # base_sigma: length scale (meters) for measuring the context (not necessarily the same as sigma_eff)
        wd_meas = np.exp(- (d_v**2) / (2.0 * (base_sigma**2)))  # unnormalized Gaussian weights vs distance
        wd_meas_sum = wd_meas.sum() + 1e-12                     # avoid divide-by-zero
        wd_meas /= wd_meas_sum                                  # normalize to sum=1 (probability-like weights)

        # --- Identify repulsive samples (z_s > 0 means "wall/obstacle"/repulsion) ---
        rep_mask = (z_s > 0)                                    # boolean mask: True where repulsion is present
        any_rep = np.any(rep_mask)                              # quick check if any repulsive samples exist

        # --- Repulsive density: how much of the weighted neighborhood is repulsive? ---
        # Interpreted as the fraction (0..1) of weighted mass that is repulsive.
        rep_density = float(wd_meas[rep_mask].sum()) if any_rep else 0.0

        # --- Mean distance to repulsion (weighted by wd_meas) ---
        # If there are repulsive samples, compute their average distance from the agent with the same Gaussian weights.
        # If none, use a large sentinel (1e6) so downstream comparisons treat it as "very far".
        mean_rep_d = float((d_v[rep_mask] * wd_meas[rep_mask]).sum() /
                        (wd_meas[rep_mask].sum() + 1e-12)) if any_rep else 1e6

        # --- Directional anisotropy of repulsion: are repulsors lined up (corridor) or all around (tight)? ---
        if any_rep and rep_mask.sum() >= 2:
            # Build a 2×N matrix U of unit vectors pointing from agent to repulsive samples.
            U = np.stack([ux[rep_mask], uy[rep_mask]], axis=0)   # shape (2, N_rep)
            w = wd_meas[rep_mask]                                # weights for those repulsive samples
            w /= (w.sum() + 1e-12)                               # normalize weights to sum=1

            # Weighted mean direction (2×1). Keepdims so we can subtract it from each column.
            mu = (U * w[None, :]).sum(axis=1, keepdims=True)     # shape (2, 1)

            # Centered directions: remove the mean so covariance captures spread/shape.
            Uc = U - mu                                          # shape (2, N_rep)

            # Weighted 2×2 covariance of centered unit vectors (directional scatter).
            # (Uc * w[None,:]) scales each column by its weight, then @ Uc.T accumulates outer products.
            C = (Uc * w[None, :]) @ Uc.T                         # shape (2, 2)

            # Eigenvalues (ascending) of covariance: lam1 ≤ lam2.
            # lam2 - lam1 large → elongated distribution; lam2 ≈ lam1 → circularly symmetric.
            eig = np.linalg.eigvalsh(C)                          # returns sorted eigenvalues for symmetric matrices
            lam1, lam2 = float(eig[0]), float(eig[1])

            # Anisotropy ∈ [0,1]: 0 means isotropic (repulsion all around),
            # close to 1 means highly directional (repulsion concentrated in one axis → hallway-like).
            anisotropy = (lam2 - lam1) / (lam2 + lam1 + 1e-12)
        else:
            # Not enough repulsive samples to estimate shape → treat as isotropic.
            anisotropy = 0.0

        # --- Heuristic classification thresholds (tweak-friendly) ---
        # "tight" if repulsion is dense nearby OR repulsion lies, on average, within ~1.2 * base_sigma.
        tight = (rep_density >= 0.35) or (mean_rep_d <= 1.2 * base_sigma)

        # "hallway" if not tight, repulsion is moderately dense and strongly anisotropic (corridor-like).
        hallway = (not tight) and (anisotropy >= 0.5) and (0.08 <= rep_density <= 0.35)

        # Otherwise "open".
        context = "tight" if tight else ("hallway" if hallway else "open")

        # Return both the label and useful diagnostics for logging/tuning.
        return context, {
            "rep_density": rep_density,   # weighted fraction of repulsive mass (0..1)
            "mean_rep_d": mean_rep_d,     # weighted mean distance to repulsive cells (meters)
            "anisotropy": anisotropy      # directional concentration of repulsion (0..1)
        }


    def step(self, dx, dy, z, unknown_mask=None):
        # dx, dy: 2D arrays (same shape as z) of cell offsets in agent-centric meters.
        #         Example: dx[i,j] = x_cell - x_agent, dy[i,j] = y_cell - y_agent.
        # z:      2D array of signed salience at each cell (neg = attractive, pos = repulsive).
        # unknown_mask: optional 2D boolean array (True = unknown/unseen) used to bias gaze only.

        import numpy as np  # local import (keeps function standalone if needed)

        d = np.hypot(dx, dy)                       # Euclidean distance of each cell from the agent.
        valid = np.isfinite(z) & (d > 1e-6)        # Use only finite z and nonzero distance (avoid divide-by-zero).
        if not np.any(valid):                      # If nothing valid in view, return "no action".
            return None, 0.0, None

        dx_v = dx[valid]; dy_v = dy[valid]; z_v = z[valid]; d_v = d[valid]  # Flattened vectors of valid samples.
        ux = dx_v / d_v;  uy = dy_v / d_v                                   # Unit direction vectors to each sample.

        # salience shaping (neg = attract, pos = repel)
        sgn = np.sign(z_v)                          # Keep only the sign of each z: -1, 0, or +1.
        mag = np.tanh(self.beta * np.abs(z_v))      # Saturate |z| to [0,1) with tanh; beta controls how fast it saturates.
        z_s = sgn * mag                             # Signed, squashed salience used for forces.

        # classify context
        context="hallway"#, _ = self._classify_context(d_v, z_s, ux, uy, self.sigma)
        # context ∈ {"tight","hallway","open"} — used to choose gains/heuristics below.

        # context params
        if context == "tight":
            #print("Context is tight")
            sigma_eff = max(1.5, self.sigma * 1.1)     # Slightly longer reach in tight spaces.
            lambda_tan_eff = max(self.lambda_tan, 0.6) # Stronger tangential slip along walls.
            r_thr_eff = min(self.r_thr, 0.20)          # Slip engages at lower repulsion.
            inflate_eff = max(self.obstacle_inflate, 1.6) # Inflate obstacles (feel them more).
            alpha_look_eff = max(0.55, self.alpha_look)   # Gaze mostly follows motion, but not fully.
        elif context == "hallway":
            #print("Context is hallway")
            sigma_eff = self.sigma                      # Baseline reach.
            lambda_tan_eff = max(self.lambda_tan, 0.6)  # Moderate slip. originally 0.5
            r_thr_eff = 0.3#min(self.r_thr, 0.15)           # Slip threshold appropriate for corridors. originally 0.25
            inflate_eff = max(self.obstacle_inflate, 1.6) # Some inflation. originally 1.1
            alpha_look_eff = 0.65                       # Gaze partly forward, partly exploratory. originally 0.65
        else:  # open
            #print("Context is open")
            sigma_eff = max(2.0, self.sigma * 0.85)     # Slightly shorter influence; focus more locally.
            lambda_tan_eff = min(self.lambda_tan, 0.3)  # Little slip; no walls to follow.
            r_thr_eff = max(self.r_thr, 0.35)           # Slip engages only with stronger repulsion.
            inflate_eff = 0.0                           # No obstacle inflation in open rooms.
            alpha_look_eff = 0.75                       # Gaze aligns more with motion when moving.

        # distance kernel
        wd = np.exp(- (d_v**2) / (2.0 * sigma_eff**2))  # Gaussian weight vs. distance (closer cells count more).

        # inflation for repulsion
        rep_scale = np.exp(- d_v / inflate_eff) if (inflate_eff and inflate_eff > 0) else np.ones_like(d_v)
        # If inflate_eff > 0: closer obstacles get extra weight (exponential). Else: neutral (all ones).

        # guard near-self weak negatives in OPEN
        z_eff = z_s.copy()                     # Start from shaped salience.
        if context == "open":
            R_GUARD = 1.0   # m (~2 cells @ 0.5 m)   # Within this radius, ignore weak negatives (self-pit).
            Z_STRONG = 0.80                         # Strength threshold: keep only strong nearby negatives.
            near = d_v <= R_GUARD                   # Distances inside the guard radius.
            weak_neg = (z_eff < 0) & (np.abs(z_eff) < Z_STRONG)  # Weakly attractive samples.
            z_eff[near & weak_neg] = 0.0            # Zero-out those local weak negatives so we don't get trapped.

        # masks
        att_mask = z_eff < 0                        # Attractive samples, after guard.
        rep_mask = z_s  > 0                         # Repulsive samples (use original z_s for repulsion).

        # OPEN: ignore far walls so nearby geometry matters
        if np.any(rep_mask) and context == "open":
            R_OPEN = 2.5  # m (~5 cells @ 0.5 m)    # Only consider obstacles within this radius in open rooms.
            rep_sel = rep_mask & (d_v <= R_OPEN)    # Selected repulsive samples.
        else:
            rep_sel = rep_mask                      # Use all repulsive samples otherwise.

        # contributions
        Ax = np.sum((-z_eff[att_mask]) * wd[att_mask] * ux[att_mask]) if np.any(att_mask) else 0.0  # Attractive X force.
        Ay = np.sum((-z_eff[att_mask]) * wd[att_mask] * uy[att_mask]) if np.any(att_mask) else 0.0  # Attractive Y force.
        Rx = np.sum(( z_s[rep_sel]) * wd[rep_sel] * rep_scale[rep_sel] * ux[rep_sel]) if np.any(rep_sel) else 0.0  # Repulsive X.
        Ry = np.sum(( z_s[rep_sel]) * wd[rep_sel] * rep_scale[rep_sel] * uy[rep_sel]) if np.any(rep_sel) else 0.0  # Repulsive Y.

        A = np.array([Ax, Ay])                      # Net attraction vector.
        R = np.array([Rx, Ry])                      # Net repulsion vector.

        # nearest wall unit vector & distance (for edge safety if needed)
        if np.any(rep_mask):
            rep_idx_all = np.where(rep_mask)[0]     # Indices of repulsive samples in the valid slice.
            imin_local = np.argmin(d_v[rep_mask])   # Index (within rep subset) of nearest repulsive cell.
            i_min = rep_idx_all[imin_local]         # Map back to index in the flattened valid arrays.
            v_wall = np.array([ux[i_min], uy[i_min]])  # Unit vector toward nearest wall (repulsive sample).
            d_min_wall = float(d_v[i_min])             # Distance to that nearest wall.
        else:
            v_wall = None                              # No walls seen.
            d_min_wall = np.inf

        # tangential slip
        R_norm = np.linalg.norm(R)                  # Magnitude of net repulsion.
        perp = np.array([-R[1], R[0]]) / (R_norm + 1e-12)  # Unit vector perpendicular to R (tangent to obstacle).
        slip = lambda_tan_eff * max(R_norm - r_thr_eff, 0.0) * perp
        # Slip pushes motion tangentially along surfaces when repulsion is strong enough.

        # base desire
        v_star = A - R + slip                       # Desired motion vector: attraction minus repulsion plus slip.
        m = np.linalg.norm(v_star)                  # Motivation magnitude (used for amplitude thresholds).

        # keep safe distance in OPEN (optional, small)
        if context == "open" and v_wall is not None:
            EDGE_TARGET = 1.5  # m                 # Preferred standoff distance to the nearest wall.
            EDGE_SAFE   = 0.6  # m                 # Minimum clearance from a wall.
            EDGE_GAIN   = 0.20                      # Small gain to bias toward/away from wall to maintain standoff.
            if d_min_wall > EDGE_TARGET:
                v_star = v_star + EDGE_GAIN * v_wall   # Too far from perimeter → nudge toward wall.
            elif d_min_wall < EDGE_SAFE:
                v_star = v_star - EDGE_GAIN * v_wall   # Too close → nudge away.
            m = np.linalg.norm(v_star)                 # Recompute magnitude after the nudge.

        # -------- deadband + hysteresis (NO IDLE SPIN / ZERO AMP WHEN IDLE) --------
        if self.moving:
            self.moving = m >= self.eps_off         # If already moving, keep moving unless m drops below eps_off.
        else:
            self.moving = m >= self.eps_on          # If idle, start moving only when m crosses eps_on.
        idle = (not self.moving) or (m < 1e-9)      # Idle = not moving or effectively zero desire.

        if idle:
            move_amp_raw = 0.0                      # No movement amplitude when idle.
            move_dir_raw = self.prev_move_dir if self.prev_move_dir is not None else 0.0  # Freeze heading while idle.
            vhat = np.array([np.cos(np.deg2rad(move_dir_raw)), np.sin(np.deg2rad(move_dir_raw))])  # Unit vector of heading.
        else:
            move_dir_raw = (np.degrees(np.arctan2(v_star[1], v_star[0])) + 360.0) % 360.0  # Motion direction in degrees.
            move_amp_raw = np.clip(self.gamma * m, 0.0, 1.0)                                # Raw amplitude in [0,1].
            vhat = v_star / (m + 1e-12)                                                    # Unit motion vector.
        # ----------------------------------------------------------------------------

        # ----------------- GAZE (explicit idle scan + small bias) -------------------
        # Unknown bias (optional)
        if unknown_mask is not None:
            unk_v = unknown_mask[valid].astype(float)  # 1.0 for unknown cells, 0.0 for known (only at valid indices).
        else:
            unk_v = np.zeros_like(d_v)                 # No unknown bias if mask not provided.

        bins = 24
        ang_bins = np.arctan2(uy, ux)                  # Angle (radians) of each sample direction.
        bin_idx = ((np.degrees(ang_bins) % 360.0) / (360.0 / bins)).astype(int)  # Sector index [0..bins-1].

        # sector scores for "open (non-repulsive)" and "unknown"
        open_w_all = wd.copy(); open_w_all[rep_mask] = 0.0                       # Only non-repulsive samples count as open.
        scores_open = np.bincount(bin_idx, weights=open_w_all, minlength=bins)   # Sum weights per sector (open).
        scores_unk  = np.bincount(bin_idx, weights=unk_v * wd,  minlength=bins)  # Sum weights per sector (unknown).

        # best sectors (only as bias)
        def sector_to_vec(best_idx):
            phi = (best_idx + 0.5) * (2.0 * np.pi / bins)   # Sector center angle.
            return np.array([np.cos(phi), np.sin(phi)])     # Unit vector pointing to that sector.
        gap_vec_open = sector_to_vec(int(np.argmax(scores_open))) if scores_open.sum() > 0 else np.array([1.0, 0.0])
        gap_vec_unk  = sector_to_vec(int(np.argmax(scores_unk ))) if scores_unk.sum()  > 0 else gap_vec_open

        # sweep oscillator
        if not hasattr(self, "scan_phi"):
            self.scan_phi = 0.0                              # Persistent phase for gaze sweeping.
        speed_open = np.deg2rad(18.0)                        # Sweep speed in open rooms (rad/step).
        speed_wall = np.deg2rad(25.0)                        # Sweep speed when against walls (rad/step).
        speed_hall = np.deg2rad(15.0)                        # Sweep speed in hallways (rad/step).

        scan_wall = (m < 0.12 and R_norm > 0.25)             # Considered "pressed" against wall.
        scan_open = (context == "open"    and m < 0.15)      # Idle/weak-motion in open space.
        scan_hall = (context == "hallway" and m < 0.15)      # Idle/weak-motion in corridor.

        if idle:
            # advance sweep
            if scan_wall:
                self.scan_phi = (self.scan_phi + speed_wall) % (2*np.pi)  # Faster sweep along walls.
            elif scan_hall:
                self.scan_phi = (self.scan_phi + speed_hall) % (2*np.pi)  # Moderate sweep in halls.
            else:
                self.scan_phi = (self.scan_phi + speed_open) % (2*np.pi)  # 360° pan in open rooms.
            val = random.choice([1, -1])
            sweep = np.array([np.cos(self.scan_phi*val), np.sin(self.scan_phi*val)])  # Unit vector of sweep angle.

            # context-specific scan basis
            if scan_wall:
                # look along wall tangent; tiny bias to unknown/open
                look_basis = (0.85 * (perp) + 0.15 * sweep)             # Prefer tangent, add a little sweep.
                bias_vec = 0.5*gap_vec_open + 0.5*gap_vec_unk           # Small bias toward interesting sectors.
                bias = 0.15
            elif scan_hall:
                # ±30° around corridor axis
                axis = np.arctan2(gap_vec_open[1], gap_vec_open[0])     # Corridor axis from open sectors.
                amp  = np.deg2rad(30.0)                                 # Oscillation amplitude.
                sweep_axis = axis + amp * np.sin(self.scan_phi)         # Oscillate around axis.
                look_basis = np.array([np.cos(sweep_axis), np.sin(sweep_axis)])
                bias_vec = 0.6*gap_vec_open + 0.4*gap_vec_unk
                bias = 0.15
            else:
                # open room: pure 360° sweep; only tiny bias so it never fixates
                look_basis = sweep                                      # Full-circle pan.
                bias_vec = 0.5*gap_vec_open + 0.5*gap_vec_unk
                bias = 0.10

            look_vec = (1.0 - bias) * look_basis + bias * (bias_vec / (np.linalg.norm(bias_vec) + 1e-12))
            alpha_eff = 0.0    # fully decouple gaze from motion while idle (pure scanning + small bias).
            eta_look  = 0.88   # faster head update so sweep is visible.
        else:
            # moving: blend heading with interesting directions
            # opening vector from non-repulsive
            if np.any(~rep_mask):
                open_w_g = wd[~rep_mask]                              # Weights for non-repulsive samples.
                ox = np.sum(open_w_g * ux[~rep_mask]); oy = np.sum(open_w_g * uy[~rep_mask])  # Weighted mean opening.
                open_vec = np.array([ox, oy]); n = np.linalg.norm(open_vec)
                open_vec = open_vec / (n + 1e-12) if n > 1e-9 else gap_vec_open               # Normalize or fallback.
            else:
                open_vec = gap_vec_open

            # curiosity direction (unknowns)
            cur_vec = gap_vec_unk                                       # Direction toward most-unknown sector.

            # weight interesting areas near current heading (cone weighting)
            head_rad = np.deg2rad(45.0)                                 # ±45° cone around heading.
            vhat_ang = np.arctan2(vhat[1], vhat[0])                     # Heading angle.
            def ang_diff(a,b):
                d = (a-b + np.pi) % (2*np.pi) - np.pi                   # Smallest signed angular difference.
                return np.abs(d)
            w_open = 0.6 if ang_diff(np.arctan2(open_vec[1], open_vec[0]), vhat_ang) <= head_rad else 0.3
            w_cur  = 0.6 if ang_diff(np.arctan2(cur_vec[1],  cur_vec[0]),  vhat_ang) <= head_rad else 0.3

            interest = (w_open * open_vec + w_cur * cur_vec)            # Blend of opening + curiosity near heading.
            if np.linalg.norm(interest) > 1e-9:
                interest /= np.linalg.norm(interest)                    # Normalize if nonzero.

            alpha_eff = alpha_look_eff                                  # How much gaze follows motion.
            eta_look  = self.eta_ang                                    # Normal gaze smoothing when moving.
            look_basis = 0.6 * interest + 0.4 * open_vec                # Base gaze target while moving.
            look_vec = alpha_eff * vhat + (1.0 - alpha_eff) * (look_basis / (np.linalg.norm(look_basis) + 1e-12))

        look_dir_raw = (np.degrees(np.arctan2(look_vec[1], look_vec[0])) + 360.0) % 360.0  # Final raw gaze angle.
        # -------------------------------------------------------------------------

        # smoothing (immediate zero when idle so no residual micro-move)
        move_dir = self._smooth_angle(self.prev_move_dir, move_dir_raw, self.eta_ang if not idle else 0.0)  # Freeze heading when idle.
        look_dir = self._smooth_angle(self.prev_look_dir, look_dir_raw, eta_look)                           # Smooth gaze.
        if idle:
            move_amp = 0.0                           # Hard zero amplitude while idle (prevents <0.5 m wiggles).
            self.prev_amp = 0.0                      # Reset memory so it doesn't leak next step.
        else:
            move_amp = (1.0 - self.eta_amp) * self.prev_amp + self.eta_amp * move_amp_raw  # Smoothed amplitude.

        # update state
        self.prev_move_dir = move_dir                # Store angles for next-step smoothing.
        self.prev_look_dir = look_dir

        return move_dir, move_amp, look_dir          # Outputs: movement direction (deg), amplitude [0..1], gaze direction (deg).


    
