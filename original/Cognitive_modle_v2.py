from memory_functions import TypeLabel,CognitiveMap,DesireController
from Long_term_memory_functionsv9 import EpisodicMemory
import pygame
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import io
import math
from collections import deque
from collections import defaultdict
import ezdxf
from collections import OrderedDict
from scipy.interpolate import griddata
import pprint
from scipy.interpolate import RectBivariateSpline
from scipy.interpolate import RegularGridInterpolator


from typing import List, Tuple, Union, Any, Dict
#from skimage.draw import line
from multiprocessing import Manager

#TO DO:
'''Cognitive map should hold as seperate sets activations and deactivations of each point.
Each larger value of already existing label is to be changed to the larger one
Each non existing label is added and stored.
Each value is to have temporal decay seperately.
When image is taken each points activations are to be summed together (accounting for the decays) and 
deactivations are to be summed together similarly.
Then those are combined and then the result is clipped to -1, 1 span. 

Sequences in patterns should not be stored, instead those should be searchable from episodic. Full re initialisation of a search is needed as well as widening.

Episodic memory should start to save stuff and from the instances it should save working state (currently actives) or event buffer with the spatial data.
What are all the required searches for episodic data????
Episodic memory needs a recall mechanism that can get full sets of data or atractor rebellor role

Episodic memory needs some forgetting mechanism. 

Semantic patterns need inducing mechanism and generalisation mechanism as well as forgetting mechanism.

Semantic memory needs near activation mechanism and search mechanisms etc. 

'''


print_needs = False



matplotlib.use("Agg")  # Use non-interactive backend for Pygame
# Initialize Pygame
pygame.init()

'''TO DO:
Check that all coordinates that are rounded somewhere are numpy arrays!!! for example in SM
STM needs a set of primitives, and agent requires a set of needs:
Need : primitive
Avoid obstacle : Detecting walls (possibly other objects with a smaller effect)
Eating : detect food as atractor (possibly turns to rebelling when not hungry?)
Playing : detect toy as atractor ( possibly turns to rebelling allso)
Exploring : rebell old positions
Escaping : Reverse heading by setting it as rebelling
Resting : current position as attractor ? '''

class Environment:
    def __init__(self, file_path=None, size=(10, 10), spacing = 0.5, scale=80):
        self.size = size
        self.spacing = spacing
        self.scale = scale
        self.elements = []
        self.border_label = 0
        self.screen_size = (size[0] * scale, size[1] * scale)
        self.screen = pygame.display.set_mode((self.screen_size[0] * 2.0, self.screen_size[1]*1.0))
        self.clock = pygame.time.Clock()
        #self.heatmap_surface = pygame.Surface((self.screen_size[0], self.screen_size[1]))

        # Borders as lines (for simplicity)
        if file_path:
            self.borders,self.size = self.extract_lines_from_dxf(file_path)
        else:
            self.borders = [[(0, 0),(size[0], 0)], [(size[0], 0),(size[0], size[1])], [(size[0], size[1]),(0, size[1])], [(0, size[1]),(0,0)]]

    def extract_lines_from_dxf(self, file_path):
        # Load the DXF file
        doc = ezdxf.readfile(file_path)
        msp = doc.modelspace()  # Get the model space where the drawing is

        lines = []
        for entity in msp:
            if entity.dxftype() == "LINE":  # Check if the entity is a LINE
                start = [entity.dxf.start.x+1.0, entity.dxf.start.y+1.0]
                end = [entity.dxf.end.x+1.0, entity.dxf.end.y+1.0]
                lines.append([start, end])
        # Convert to a NumPy array for easy min/max calculations
        arr = np.array(lines).reshape(-1, 2)  # Reshape into a 2D array of (x, y) points

        # Find min/max for X and Y
        min_x, max_x = arr[:, 0].min(), arr[:, 0].max()
        min_y, max_y = arr[:, 1].min(), arr[:, 1].max()
        for line in lines:
            line[0][0] = line[0][0]-min_x
            line[1][0] = line[1][0]-min_x

            line[0][1] = line[0][1]-min_y
            line[1][1] = line[1][1]-min_y
        return lines, (max_x-min_x, max_y-min_y)

    def add_element(self, element):
        self.elements.append(element)

    def distance_from_circle_center_to_line(self , line, new_position, hitbox_size):
        # Extract line points and circle center point
        (x1, y1), (x2, y2) = line
        x_c, y_c = new_position

        # Calculate the denominator (line segment length)
        denominator = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)

        # Handle edge case where the segment is just a point
        if denominator == 0:
            distance = math.sqrt((x_c - x1)**2 + (y_c - y1)**2)
            return distance <= hitbox_size

        # Calculate the projection factor t (clamped between 0 and 1)
        t = ((x_c - x1) * (x2 - x1) + (y_c - y1) * (y2 - y1)) / (denominator**2)
        t = max(0, min(1, t))  # Restrict t to stay within segment bounds

        # Compute the closest point on the segment
        closest_x = x1 + t * (x2 - x1)
        closest_y = y1 + t * (y2 - y1)

        # Calculate the perpendicular distance from the circle center to the closest point
        distance = math.sqrt((x_c - closest_x)**2 + (y_c - closest_y)**2)
        return distance , [closest_x,closest_y]

    def is_collision(self, new_move, element):
        new_position = new_move
        hitbox_size = element.radius  # Half the size of the square hitbox
        
        #print(hitbox_size)
        for border in self.borders:
            
            distance, collision_point = self.distance_from_circle_center_to_line(border, new_position, hitbox_size)
            if distance < hitbox_size:#So it collides with a wall
   
                return True, collision_point

        # Check collision with other elements
        for other in self.elements:
            if other is element:
                continue  # Skip itself
            

            distance = np.linalg.norm(new_position - other.coordinates)
            mutual_distance = other.radius + element.radius
            if distance < mutual_distance:  # Colliding with another hitbox
                coord1 = np.array(new_position)
                coord2 = np.array(other.coordinates)
                if other.type == "food":
                    element.needs[1] -= 800/(151.2*3600)/30#Maximum load at a timestep is 209.45W so feeding rate is 4*that. And its handled as units of total energy
    
                return True, new_position

        return False, None

    def visualize_heatmap(self, grid, surface, scale, spacing):
        """
        Takes a 2D numpy array (grid) and visualizes it on a Pygame surface.
        Scale is how many pixels equal one distance unit in coordinates and spacing is the distance between grid points in distance units
        The grid values determine intensity, and the whole image is scaled up by 'scale'.
        """
        
        # Normalize grid values to 0-255
        if grid.max() > 0:
            grid = (grid / grid.max()) * 255
        grid = grid.astype(np.uint8)

        # Convert grayscale to RGB (intensity for all color channels)
        heatmap_rgb = np.stack([grid] * 3, axis=-1)  # Shape: (H, W, 3)

        # Convert NumPy array to Pygame surface
        heatmap_surface = pygame.surfarray.make_surface(heatmap_rgb)
        screen_size = self.size*scale
        coefficient = int((screen_size[1])/grid.shape[1])*1.1
        # Scale the surface to match the display
        scaled_surface = pygame.transform.scale(heatmap_surface, (grid.shape[1] * int(scale), grid.shape[0] * int(scale)))#* int(scale)

        # Blit the scaled heatmap onto the main surface
        surface.blit(scaled_surface, (grid.shape[0] * scale*spacing, 0))

    def visualize_field_3d(self, field, surface, scale, dot_coordinates = []):
        """
        Creates a 3D isometric plot of the heatmap where values represent height.
        
        - `grid`: 2D numpy array of values
        - `surface`: Pygame surface where the heatmap will be displayed
        - `scale`: How many pixels equal one unit in coordinates
        - `spacing`: Distance between grid points in world units
        """
        X,Y,Z = field

        # Create 3D figure
        fig = plt.figure(figsize=(5, 5), dpi=100)
        ax = fig.add_subplot(111, projection='3d')
        #ax.set_xlim(-1, np.max(X))
        #ax.set_ylim(-1, np.max(Y))

        # Plot surface
        ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor='k')

        if any(dot_coordinates):
            y_dot, x_dot = dot_coordinates
            # Get the z-coordinate from the grid at the (x_dot, y_dot) position
            z_dot = 1#grid[int(y_dot / spacing), int(x_dot / spacing)]+0.1
            ax.scatter(x_dot*2, y_dot*2, z_dot, color='r', s=50)  # s=100 sets the size of the dot

        #arguments are y coordinate x coordinate z coordinate? origin at top left
        #ax.scatter(1, 1, 0.1, color='r', s=50)#Is at left top 
        


        # Adjust view angle (isometric perspective)
        ax.view_init(elev=90, azim=0)  # Adjusted for better isometric projection

        # Hide axes
        #ax.set_xticks([])
        #ax.set_yticks([])
        #ax.set_zticks([])
        ax.axis("off")
        ax.set_box_aspect([1,1,0.5])

        # Save plot to a BytesIO object
        buf = io.BytesIO()
        plt.savefig(buf, format="PNG", bbox_inches="tight", pad_inches=0, transparent=True)
        plt.close(fig)

        # Load image as Pygame surface
        buf.seek(0)
        image = pygame.image.load(buf)
        image = pygame.transform.scale(image, (X.shape[1]* scale*0.5, X.shape[0] * scale*0.5))

        # Blit the 3D heatmap on the right side of the Pygame window
        surface.blit(image, (self.screen_size[0]-100, -100))  # Position on right side

    def visualize_dual_field_2d(self, field1, field2, surface, scale, dot_coordinates, heading_angle):
        """
        Creates 2D heatmaps for two fields and overlays them in a Pygame surface.
        
        - `field1`: Tuple (X1, Y1, Z1) representing the first 2D field (X and Y are coordinate grids, Z is the value matrix)
        - `field2`: Tuple (X2, Y2, Z2) representing the second 2D field
        - `surface`: Pygame surface where the heatmaps will be displayed
        - `scale`: Scaling factor to adjust heatmap size in pixels
        - `dot_coordinates`: (x, y) coordinates for placing a red dot
        - `heading_angle`: Angle (in degrees) for drawing a directional arrow
        """
        
        # Extract data from fields
        
        args = field1
        X1=args[0]
        Y1= args[1]
        Z1= np.where(args[2] == None, 0, args[2]).astype(float)
        #print(args)
        args = field2
        X2=args[0]
        Y2= args[1]
        Z2=np.where(args[2] == None, 0, args[2]).astype(float)
        #print(args)
        
        # Create figure with two subplots (one for each field)
        fig, axes = plt.subplots(2, 1, figsize=(5,10), dpi=200)
        
        # Function to plot a heatmap with a dot and arrow
        def plot_field(ax, X, Y, Z, title):
            heatmap = ax.pcolormesh(X, Y, Z, cmap="viridis", shading='auto')
            fig.colorbar(heatmap, ax=ax)  # Add color scale
            ax.set_title(title)
            ax.invert_yaxis()

            # Plot the red dot at given coordinates
            x_dot, y_dot = dot_coordinates
            ax.scatter(x_dot, y_dot, color='r', s=50, label='Position')
            
            # Compute arrow endpoint using heading angle
            arrow_length = 1
            x_end = x_dot + arrow_length * np.cos(np.radians(heading_angle))
            y_end = y_dot + arrow_length * np.sin(np.radians(heading_angle))
            ax.arrow(x_dot, y_dot, x_end - x_dot, y_end - y_dot, head_width=0.2, head_length=0.2, fc='r', ec='r', label='Heading')
            
            #ax.legend()
        
        # Plot both fields
        plot_field(axes[0], X1, Y1, Z1, "Field")
        plot_field(axes[1], X2, Y2, Z2, "Cognitive map")
        
        # Adjust layout
        plt.tight_layout()
        
        # Save plot to a BytesIO object
        buf = io.BytesIO()
        plt.savefig(buf, format="PNG", bbox_inches="tight", pad_inches=0, transparent=True)
        plt.close(fig)
        
        # Load image as Pygame surface
        buf.seek(0)
        image = pygame.image.load(buf)
        image = pygame.transform.scale(image, (X1.shape[1]* scale*0.8, X1.shape[0] * scale*0.8))  # Double height for two plots
        
        # Blit the 3D heatmap on the right side of the Pygame window
        surface.blit(image, (self.screen_size[0]-100, 0))  # Position on right side
                

        
    def visualize_vector_field(self, vector, surface, scale, heading_degrees=0):
        angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        
        # Adjust the angles by the heading (in radians)
        #heading_radians = np.deg2rad(heading_degrees)
        #angles += heading_radians
        vector = vector/vector.max()
        # Create 2D vectors for x and y coordinates
        x = vector * np.cos(angles)
        y = vector * np.sin(angles)

        # Start drawing the vectors using Pygame
        origin = (surface.get_width()*0.75-25 , surface.get_height() *0.5-25)  # Set origin in center of the surface

        if True:#Just vectors
            for i in range(12):
                if vector[i] > 0:
                    # Scale the vectors for display
                    end_point = (origin[0] + int(x[i] * scale*4), origin[1] + int(y[i] * scale*4))
                    pygame.draw.line(surface, (0, 0, 255), origin, end_point, 2)  # Blue line for each vector
        else:
                        # Create the list of points that define the vectors
            points = []
            for i in range(12):
                if True:#vector[i] > 0:
                    end_point = (origin[0] + int(x[i] * scale * 4), origin[1] + int(y[i] * scale * 4))
                    points.append(end_point)
                    pygame.draw.line(surface, (0, 0, 255), origin, end_point, 2)  # Blue line for each vector
            
            # Now, fill the area between the vectors with a gradient
            for i in range(12):
                next_i = (i + 1) % 12  # Wrap around to the first point at the end
                print(f"Current index: {i} and next index: {next_i}")
                x1, y1 = points[i]
                x2, y2 = points[next_i]
                
                # Calculate the color based on the distance from the origin (the magnitude of the vector)
                distance1 = vector[i]  # Using the normalized vector value as distance
                distance2 = vector[next_i]
                
                # Map the distances to a color scale (lighter as the distance increases)
                color1 = (255, 255 - int(distance1 * 255), 255 - int(distance1 * 255))  # Color closer to white
                color2 = (255, 255 - int(distance2 * 255), 255 - int(distance2 * 255))
                color = [(a + b) // 2 for a, b in zip(color1, color2)]
                # Draw the area between vectors using a polygon
                pygame.draw.polygon(surface, color, [origin, points[i], points[next_i]], 0)
                
                


    def update(self):
        # Clear environment view
        self.screen.fill((255, 255, 255))

        # Draw borders
        for line in self.borders:
            start = line[0]
            end = line[1]
            pygame.draw.line(
                self.screen, (0, 0, 0),
                (start[0] * self.scale, start[1] * self.scale),
                (end[0] * self.scale, end[1] * self.scale),
                2
            )
        
        # Update and draw elements
        for element in self.elements:
            if element.type == 'moving':
                element.execute_move()
                element.draw(self.screen, self.scale)
                
            elif element.type == 'controlled': 
                constant_grid = np.meshgrid(np.arange(int(self.size[0]/self.spacing)+12), np.arange(int(self.size[1]/self.spacing)+12))
                constant_x = (constant_grid[0]-6) * self.spacing  # Offset by 6 to center the grid
                constant_y = (constant_grid[1]-6) * self.spacing  # Offset by 6 to center the grid
                constant_z = np.zeros_like(constant_x)
                #Field is x,y,z numpy array
                if element.STM.snapshot != None:
                    #print("Snapshot contains something")
                    #field1, field2 = element.SM.grid_extension((constant_x,constant_y,constant_z), element.STM.CognitiveMap.get_common())
                    #labels 0 = position, 1= heading, 2= walls, 3= agent element, 4=object element, 5= visually seen opening, 6= touch point field
                    #global_x = field1[0]+field2[0]
                    #global_y = field1[1]+field2[1]
                    #global_z = field1[2]+field2[2]

                    #global_x, global_y, global_z = element.STM.CognitiveMap.get_common()#Full map memory trace
                    X,Y,Z = element.STM.CognitiveMap.get_layer(1,"average")
                    full_field =(X,Y,Z)#Gives out X,Y,Z arrays
                    #print(Z)
                    #print("full")
                    #print(full_field.values)
                    #global_x, global_y, global_z = element.STM.CognitiveMap.get_common_area('0', full_field = True)#The snap shot used in determine
                    location_field = element.STM.SM.get_observation("location")
                    
                    X,Y,Z = element.STM.CognitiveMap.get_layer(0,"average",location_field)
                    #print(Z)
                    action_field = (X,Y,Z)
                    #X,Y,Z,r= element.STM.SM.get_observation("SM-visual-open-position-value")#"SM-self-location-position-value")
                    
                    #action_field = (X,Y,Z)  
                    #SM-visual-heading-position-value
                    #SM-self-location-position-value
                    #SM-visual-2-position-value
                    #print(global_x.shape)
                    #global_x, global_y, global_z = element.STM.SM.get_observation('1')
                    #global_x, global_y, global_z = element.STM.SM.get_observation('5')
                else:
                    print("Snapshot empty, cant visualise fields in enviroment update")
                    global_x = constant_x
                    global_y = constant_y
                    global_z = constant_z
                    full_field = (global_x,global_y,global_z)
                    action_field = (global_x,global_y,global_z)

                coordinates = element.coordinates
                heading_angle = element.heading

                #Uncomment this to show the fields
                #if element.STM.snapshot != None and len(element.STM.snapshot) > 3:
                    #self.visualize_dual_field_2d(action_field, full_field, self.screen, self.scale, coordinates, heading_angle)


                #self.visualize_field_3d((global_y,global_x,global_z), self.screen, self.scale)# ,element.coordinates)#element.coordinates
             

                #Execute the determined move
                #Execute possible other actions
                element.SM.clear_sensory_memory()#Everything is from last timestep
                element.execute_move()
                element.draw(self.screen, self.scale)#Draws the result in screen

                #Update hunger when eating !!!!!!!!!!!!
                #element.needs[1]


                #Update sensory memory after actions (SM)
                #Evolve needs after actions (agent)
                #Evolve primitives based on needs (allso removes map elements) (STM)
                #Construct new snap shot based on primitives (STM)
                #Update LTM with snap shot (STM)
                #Update map with snap shot (STM)
                element.memory_systems_update()

                #Determine move and other actions based on information in STM
                #Set movement and other actions in agent
                #Does nothing if sleeping
                element.determine()
                
            else:
                element.draw(self.screen, self.scale)


        pygame.display.flip()
    
    
    def get_visible_section_points(self, source_element):
        visible_sections = defaultdict(list)
        
        x, y = source_element.coordinates#Coordinates of the caller in x,y as numpy array
        
        # Generate ray angles from (heading - range/2) to (heading + range/2) with 2-degree steps
        angles = source_element.view_angles+source_element.heading#View angles compensated with heading
        
        #print("At get_visible_section_points")
        #print(x,y)
        #print(angles[0])
        for angle in angles:#Go through all view beans
            radian_angle = math.radians(angle)
            #print(radian_angle)
            direction = np.array([math.cos(radian_angle), math.sin(radian_angle)], dtype=np.float64)
            
            intersection = None
            closest_distance = float('inf')
            intersection_label = None
            
            
            # Check intersections with borders
            for border in self.borders:
                intersect_point = self.ray_intersect_line((x, y), direction, border)
                #print(intersect_point)
                if intersect_point:
                    distance = np.linalg.norm(np.array(intersect_point) - np.array([x, y]))
                    if distance < closest_distance:
                        closest_distance = distance
                        intersection = np.array(intersect_point, dtype=np.float64)
                        intersection_label = self.border_label
                        
                        
            
            # Check intersections with elements
            for element in self.elements:
                if element == source_element:
                    continue
                for segment in element.get_edges():  # Assumes elements have a method to get their edge segments
                    intersect_point = self.ray_intersect_line((x, y), direction, segment)
                    #print(intersect_point)
                    if intersect_point:
                        distance = np.linalg.norm(np.array(intersect_point) - np.array([x, y]))
                        if distance < closest_distance:
                            closest_distance = distance
                            intersection = np.array(intersect_point, dtype=np.float64)
                            intersection_label = element.label  # Assumes elements have a label attribute
                            
                            
            
            
            visible_sections[str(intersection_label)].append(intersection)
        #print(visible_sections)
        return visible_sections
    
    def ray_intersect_line(self, origin, direction, line):
        """
        Computes the intersection of a ray with a line segment.
        """
        (x1, y1), (x2, y2) = line
        x3, y3 = origin
        x4, y4 = x3 + direction[0], y3 + direction[1]
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if denom == 0:
            return None  # Parallel lines
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
        
        if 0 <= t <= 1 and u >= 0:
            intersection_x = x1 + t * (x2 - x1)
            intersection_y = y1 + t * (y2 - y1)
            return [intersection_x, intersection_y]
        
        return None
    
    

class Element:
    def __init__(self, label, shape, element_type, heading, coordinates, environment, side_lenght,):
        self.label = label
        self.shape = shape
        self.type = element_type
        self.sideLenght = side_lenght
        self.radius = side_lenght/2
        self.heading = heading  # In degrees. In screen coordinates x is right and degrees go CW from 0 to 360
        self.coordinates = np.array(coordinates, dtype=float)
        self.pending_move = None  # Tuple (heading_vector, new_coordinates)
        self.environment = environment
        self.view_angles = np.arange(-30, 30+1, 1, dtype=np.float64)
        self.position_history = []

        self.needs = [0,0,0,0,0,0,0]#sleep, hunger, boredom, physical fatique, mental fatique, physical security, mental security
        self.need_names = ['sleep', 'hunger', 'boredom', 'physical fatique', 'mental fatique', 'physical security', 'mental security']
        #Initialised with the same looking and heading direction
        self.controls = [self.heading,0,self.heading]#Current movement direction, current movement amplitude, current heading direction (direction of where it looks)
        #lisää control targetit ja siten että toteutuneet on ne jotka voitiin tehdä
        self.sources = ['sleep', 'hunger', 'boredom', 'physical fatique', 'mental fatique', 'physical security', 'mental security', 'move_degrees', 'move_amplitude', 'head_degrees', 'timing']
        self.max_turnspeed = 2.5#Degrees in 1/30 sek
        
        self.max_forwardspeed = 0.05#Meters in 1/30 sek
        self.max_forwardrate = self.max_forwardspeed/2#Maximum movement acceleration
        #print(self.view_angles)
        #Initialise working memory
        if self.type == 'controlled':
            self.SM = SensoryMemory(self)
            self.LTM = EpisodicMemory(self)
            self.STM = ShortTermMemory(self, self.SM,self.LTM)
            
        else:
            self.SM = None
        self.hitbox = self.calculate_hitbox(self.heading)

    def set_movement(self, move_deg,move_amp,head_deg):
        """
        Make changes into agents movement and heading based on the requested and what is possible.
        Actual change debends on wat is possible. 
        Changes control variables that are then executed in the execute move
        Degrees go from 0 (right) 90 (down) 180 (left) 270 (up) and coordinates go x grows to right y grows down
        Collision handled in execute move.
        amp are amplitudes and not accelerations and are in meters
        """
        #CWC originally = limit value / maximum work capacity => aprox 0.4 of maximum capacity. Changed to motor power
        #Beta should change according to ramp rate of the efforts. So suddent sprint has more effect. Range 1.1-1.5
        #Fatique rate for 1/30 s tick and 10 min to maximum
        CWC=79.2
        beta=1.2
        fatigue_rate=0.000103

        MoveSpeed =  self.max_forwardspeed * (0.7 + 0.3 * (1 - self.needs[1]))#Hunger limits the maximum movement speed
        MoveAccel = self.max_forwardrate * (0.5 + 0.5 * (1 - self.needs[3]))#Physical fatique limits the change in speed
        TurnSpeed =  self.max_turnspeed * (0.5 + 0.5 * (1 - self.needs[3]))#Fatique limits the maximum amount of change in heading
        
        
        new_controls = [0,0,0]
        power_use_coefficient = 0 #Scaled from 0 to 3 where movement speed movement acceleration and rotational acceleration all have equal weight
        #Handle movement
        if self.controls[1] == 0:#Special case of standing still
            new_controls[0] = move_deg#Implement the requested heading 
            new_controls[1] = np.min([move_amp,MoveSpeed,MoveAccel])#Implement requested heading by limiting it with max possible speed and acceleration
            power_use_coefficient += new_controls[1]/self.max_forwardspeed
            power_use_coefficient += new_controls[1]/self.max_forwardrate
        elif move_amp == 0:#Special case of stop request
            new_controls[0] = self.controls[0]#Keep the direction
            new_controls[1] = np.max([(self.controls[1]-MoveAccel),0])#Decelerate to 0
            power_use_coefficient += new_controls[1]/self.max_forwardspeed
            power_use_coefficient += new_controls[1]/self.max_forwardrate
        else:
            V_old = np.array([np.cos(np.deg2rad(self.controls[0])), np.sin(np.deg2rad(self.controls[0]))])#unit vector towards current movement direction
            V_request = np.array([np.cos(np.deg2rad(move_deg)), np.sin(np.deg2rad(move_deg))])#Unitvector towards the desired direction
            V_change = V_request*move_amp-V_old*self.controls[1]#Vector that is the size of change
            #print(f"Set movement old request and change {V_old} {V_request} {V_change}")
            if np.all(V_change == 0):#All elements are zero so continue with the current heading and speed to 0
                new_controls[0] = self.controls[0]
                #Check that current speed is possible
                new_controls[1] = 0.0#np.min([self.controls[1],MoveSpeed])
            else:
                accel_change = np.sqrt(V_change[0]**2+V_change[1]**2)#What is the change amplitude
                if accel_change > MoveAccel:#If change is too large scale it down
                    V_change = V_change*(MoveAccel/accel_change)
                V_new = V_old*self.controls[1] + V_change
                NewSpeed = np.sqrt(V_new[0]**2+V_new[1]**2)#Movement speed with this change
                #print(f"Old speed change new speed {self.controls[1]} {accel_change} {NewSpeed}")
                power_use_coefficient += accel_change/self.max_forwardrate
                #At this stage if the New speed is larger than the possible move speed, the change vector should actually be changed
                #But im using a cheat here and just scale down
                if NewSpeed > MoveSpeed:#If change is too large scale it down
                    V_new = V_new*(MoveSpeed/NewSpeed)
                    NewSpeed = MoveSpeed
                #print(f"old and new vectors {V_old*self.controls[1]} {V_request*move_amp} {V_new*NewSpeed}")
                new_controls[1] = NewSpeed#Speed corresponds to the amplitude
                power_use_coefficient += new_controls[1]/self.max_forwardspeed
                V_new = V_new/NewSpeed#Normalise the new speed vector to unit vector
                angle_rad = np.arctan2(V_new[1], V_new[0])        #arctan2(y, x) returns angle in radians from -π to π
                angle_deg = np.degrees(angle_rad)         # convert to degrees
                #print(f"set movement old direction new direction {self.controls[0]} {(angle_deg + 360) % 360}")
                new_controls[0] = (angle_deg + 360) % 360       # normalize to [0, 360]

        #Handle turning 
        if head_deg == self.controls[2]:#No change in heading needed
            new_controls[2] = self.controls[2]
        else: 
            pos_change = (self.controls[2]-head_deg)% 360
            neg_change = (head_deg-self.controls[2]) % 360
            #print(f"Changes {pos_change} {neg_change}")
            if np.abs(pos_change) < np.abs(neg_change):#Change in positive degree direction
                change = pos_change#(head_deg - self.controls[2]) % 360
                if change >TurnSpeed:
                    change = TurnSpeed
                power_use_coefficient += change/self.max_turnspeed
                new_controls[2] = (self.controls[2] - change) % 360
            else:#Change in negative direction
                change = neg_change#(self.controls[2]-head_deg) % 360
                if change >TurnSpeed:
                    change = TurnSpeed
                power_use_coefficient += change/self.max_turnspeed
                new_controls[2] = (self.controls[2] + change) % 360
        
        #Use the results and evolve needs
        #print(f"Old controls {self.controls[0]} {self.controls[1]} {self.controls[2]}")
        self.controls = new_controls#Set the resulting values as controls
        #print(f"New controls {self.controls[0]} {self.controls[1]} {self.controls[2]}")
        effort = 4*power_use_coefficient*16.5 #Power usage of 4 legs in watts
        overload = max(0.0, effort - CWC)#If power usage is more than critical work cabacity its a overload
        self.needs[1] += (effort)/(151.2*3600)/30#Evolve hunger
        if overload > 0:#Evolve fatique
            self.needs[3] += fatigue_rate * (overload ** beta)
            
            
                
            
    
        

    def update_needs(self):
        '''Runs the updates that effect into need levels. Needs updated also in effecting areas. Here the periodic changes happen as change of amplitude in 1/30 seconds
        Sleep = exponential cycle. Sleep initialisation reguires sleep need and boredom (calmness). Sleep initiation is a state
        Hunger= basic energy cost+activity energy cost- energy gain. relates to maximum energy (12 Ah*12.6V)Wh. BEC = 0.5W+12*0.85W, AEC = thinking (0.75W) + full movement (12*16.5W)
        Boredom = increases in time (full in 15 minutes if no stimulus), amount of stimulus decreases fully in 2 minutes'''
        #sleep, hunger, boredom, physical fatique, mental fatique, physical security, mental security
        #Update sleep
        global print_needs

        #Trigger the sleep state if possible/ needed

        #Update hunger basic cost
        self.needs[1] += (0.5+12*0.85)/(151.2*3600)/30#Energy used per second/total energy in joules = energy used in seconds / 30 energy used in 1/30 sek

        #Update boredom k_relief=0.00192
        k_boredom=0.000256#No stimulus increases to full boredom in 15 minutes with tick size of 1/30 s
        self.needs[2] += k_boredom * (1 - self.needs[2])  # nonlinear accumulation

        #Update physical fatique
        recovery_physical=0.006
        self.needs[3] -= recovery_physical

        #Update mental fatique
        recovery_mental = 0.00001
        self.needs[4] -= recovery_mental
        
    
        for i in range(len(self.needs)):
            if self.needs[i] < 0:
                self.needs[i] = 0
            elif self.needs[i] > 1:
                self.needs[i] = 1
        
        if print_needs:
            need_print = "Needs "
            for name, val in zip(self.need_names, self.needs):
                # Convert NumPy values to native Python types for formatting
                if isinstance(val, (np.floating, float, int)):
                    formatted = f"{float(val):.2g}"  # 3 significant figures
                else:
                    formatted = str(val)  # fallback for anything else
                need_print += name + ": "+formatted + " "
            #self.need_names
            print(need_print)

    def determine(self):
        '''Called from the enviroment after new sensory data. Eventually this should use long term memory to determine 
        actions based on snap shots and long term memory. Finally this should input the data to map also.
        Calling determine in STM would use the snapshots to get control parameters using long term memory.
        and end in experience'''
        #Determine move and other actions (STM) and extract the necessary parameters. Called after memory update

        #Determine heading based on map actractor point in proximity
        move_deg,move_amp,head_deg = self.STM.determine_actions()#amp comes in between 0 and 1
        #Handle undeterminen special cases
        if move_deg == None:
            move_deg = self.controls[0]
        if move_amp == None:
            move_amp = self.controls[1]
        if head_deg == None:
            head_deg = self.controls[2]
        #atract_heading = self.STM.atraction_degrees#Negative is upwards in screen coordinates
        #print(f"STM given parameters {move_deg} {move_amp} {head_deg} at element determine")
        #print(f"requested {move_deg} {move_amp*self.max_forwardspeed} {head_deg}")
        self.set_movement(move_deg,move_amp*self.max_forwardspeed,head_deg)#Change in heading in degrees and amplitude of one step in meters

    def memory_systems_update(self):
        #Update sensory memory after actions have been done using execute_move (SM)
        self.SM.update_sensory_memory()
        #Evolve needs after actions (agent)
        self.update_needs()
        #Evolve primitives based on needs (allso removes map elements) (STM)

        
        #Construct new snap shot based on primitives (STM)
        #Update LTM with snap shot (STM)
        #Update map with snap shot (STM)
        self.STM.create_snapshot()
                
                

    def execute_move(self):
        """
        Use control variables to make a move
        """
        self.heading = self.controls[2]
        if self.controls[1] != 0:#If controls say to move
            #Calculate new coordinates
            rad = np.deg2rad(self.controls[0])
            new_position = self.coordinates + np.array([np.cos(rad), np.sin(rad)])*self.controls[1]
        
            collision, coordinates = self.environment.is_collision(new_position, self)
            rad_angle = rad

            while collision:
                self.SM.new_touch_field(new_position)
                rad_angle += np.pi/15
                new_position = self.coordinates + np.array([np.cos(rad_angle), np.sin(rad_angle)])*self.controls[1]
                collision, coordinates = self.environment.is_collision(new_position, self)
            
            self.coordinates = new_position

            #if not collision:
                #self.coordinates = new_position
            #else:
                
                #self.controls[1] = -self.controls[1]
                #self.coordinates = self.coordinates#coordinates
                #self.SM.new_touch_field(new_position)#was #coordinates
            self.hitbox = self.calculate_hitbox(self.heading)

                
                

    def calculate_hitbox(self, heading):
        """
        Calculate the oriented square hitbox for the element.
        """
        size = self.radius  # Half the side length of the square
        radians = np.deg2rad(heading)
        rotation_matrix = np.array([
            [np.cos(radians), -np.sin(radians)],
            [np.sin(radians), np.cos(radians)]
        ])
        corners = np.array([
            [-size, -size],
            [size, -size],
            [size, size],
            [-size, size]
        ])
        return np.dot(corners, rotation_matrix.T) + self.coordinates
    
    def get_edges(self):
        return [[self.hitbox[0],self.hitbox[1]],[self.hitbox[1],self.hitbox[2]],[self.hitbox[2],self.hitbox[3]],[self.hitbox[3],self.hitbox[0]]]

    def draw(self, screen, scale):
        if self.shape == 'circle':
            pygame.draw.circle(
                screen, (0, 0, 255),
                (int(self.coordinates[0] * scale), int(self.coordinates[1] * scale)),
                int(self.radius * scale), 2
            )
        elif self.shape == 'box':
            #print("draws as box")
            points = [(self.hitbox[i][0] * scale, self.hitbox[i][1] * scale) for i in range(4)]
            pygame.draw.polygon(screen, (255, 0, 0), points, 2)
            #if len(self.position_history) > 1:
                #for dot_position in self.position_history:
                    #pygame.draw.circle(screen, (0, 255, 0), dot_position* scale, 2)
            #self.position_history.append(self.coordinates)

        if self.type == 'moving' or self.type == 'controlled':
            radians = np.deg2rad(self.heading)
            dx, dy = np.cos(radians) * scale/2, np.sin(radians) * scale/2
            pygame.draw.line(
                screen, (0, 255, 0),
                (int(self.coordinates[0] * scale), int(self.coordinates[1] * scale)),
                (int(self.coordinates[0] * scale + dx), int(self.coordinates[1] * scale + dy)),
                1
            )
            #if len(self.position_history) > 1:
                #for dot_position in self.position_history:
                    #pygame.draw.circle(screen, (0, 255, 0), dot_position, 0.1*scale)
            #self.position_history.append(self.coordinates)






class ShortTermMemory:
    def __init__(self, agent, SM, LTM):
        self.agent = agent
        self.SM = SM
        self.LTM = LTM
        layers = [
            {
                "align": "position",
                "track": "value",
                "handling": "sum",#sum, max, average
                #"multiplier": "role",
                "dimensionality": ["x", "y", "z"]
            },
            #{I have no idea why this was here but ill keep it to be safe
                #"align": "source",
                #"track": "value",
                #"handling": "sum",
                #"dimensionality": ["x", "y"]
            #}
        ]#How map additions are handled is controlled at create snapshot
        self.CognitiveMap = CognitiveMap(span=440*10, tolerance=0.01, decay=0.98, layers=layers)
        self.snapshot = None#List with components of form [label,field,is_atractor]. Starts as None 
        self.old_snapshots = {}
        
        self.controller = DesireController()
        self.label_of_position = '0'
        
        #Numerous determined parameters
        self.atraction_degrees = None # Negative goes up from x in screen coordinates
        self.determine_range = 1 #Index range around the center used in determine

        #CHANGE THE TIME FROM A INTEGER TO SOME HOW REFLECT TIME SPANS
        #SO THAT IT WOULD BE FOR EXAMPLE A WAVE THAT CAN BE USED GENERALLY. MAKE THE CHANGES ALSO TO LONGTERM PART SO THE PATTERN IS HANDLED CORRECTLY
        self.encoder = 0#TimeEncoder()

        #self.definition = StateVectorDefinition()
        #definition.add_source("forward_speed", var_type="control", initial_value=2.0)
      

        
    
    def determine_actions(self):
        '''Calls for the use of long term memory. Would use the new snapshot and map in long term memory
        and inputs the information to map. 
        Returns control parameters and does all interactions between memory systems. Returned parameters are "wishes" and 
        actual ones debend on what is possible and given as degrees and amplitude 0 to 1, Amplitude changed into 
        meters in next step
        When returns None it indigates no change of component
        
        MIGHT NEED TO BE REEVALUATED!!!!!!!!!!!!!!!!!!!
        '''
        #move_deg,move_amp,head_deg
        #Move deg kulman on oltava aina johonkin suuntaan. Jos tulos on oma ruutu käytetään nykyistä.
        if True:
            ax,ay = self.agent.coordinates
            position_field = self.SM.get_observation("location")
            #hit_field = self.SM.get_observation("hit")
            #if hit_field is not None:
                #print("its hitting")
            X,Y,Z = self.CognitiveMap.get_layer(0,"average")#,position_field

            #Recent atractors
            aX,aY,aZ = self.CognitiveMap.get_layer(1,"average")#Recent atractors
            #Recent rebellors
            rX,rY,rZ = self.CognitiveMap.get_layer(3,"average")#Recent rebellors
            Z_mask = np.ones_like(Z, dtype=bool)

            # Grid info (adjust these according to your X, Y)
            x0 = X[0, 0]  # starting X value
            y0 = Y[0, 0]  # starting Y value
            dx = 0.5      # spacing in X
            dy = 0.5      # spacing in Y

            # Convert aX, aY, aZ to 1D
            aX_flat = np.ravel(aX)
            aY_flat = np.ravel(aY)
            aZ_flat = np.ravel(aZ)

            # Select only points where aZ == 0
            mask_zero = (aZ_flat == 0)

            # Get only those points
            ax_zero = aX_flat[mask_zero]
            ay_zero = aY_flat[mask_zero]

            # Compute indices directly (integer math)
            ix = ((ax_zero - x0) / dx).astype(int)
            iy = ((ay_zero - y0) / dy).astype(int)

            # Set corresponding positions in Z_mask to False
            Z_mask[iy, ix] = False

            # Convert aX, aY, aZ to 1D
            rX_flat = np.ravel(rX)
            rY_flat = np.ravel(rY)
            rZ_flat = np.ravel(rZ)

            # Select only points where aZ == 0
            mask_zero = (rZ_flat == 0)

            # Get only those points
            rx_zero = rX_flat[mask_zero]
            ry_zero = rY_flat[mask_zero]

            # Compute indices directly (integer math)
            ix = ((rx_zero - x0) / dx).astype(int)
            iy = ((ry_zero - y0) / dy).astype(int)

            # Set corresponding positions in Z_mask to False
            Z_mask[iy, ix] = False

            X = X-ax
            Y = Y-ay
            #if hit_field is not None:
                #A bandage for when it gets stuck by hittin
                #X=aX-ax
                #Y=aY-ay
                #Z=aZ
                #move_dir, move_amp, look_dir = self.controller.step(X, Y, Z)
            #else:
            #Unknown mask True for cells with no known data and False for cells with known data. Shaped as Z array
                #move_dir, move_amp, look_dir = self.controller.step(X, Y, Z,Z_mask)

            move_dir, move_amp, look_dir = self.controller.step(X, Y, Z,Z_mask)
            #X,Y,Z = self.CognitiveMap.get_layer(0,"average",position_field)
            #print(Z)
            return move_dir, move_amp, look_dir
            
        if False:
            position = self.agent.coordinates
            current_controls = self.agent.controls
            current_move = np.array([np.cos(np.deg2rad(current_controls[0])), np.sin(np.deg2rad(current_controls[0]))])
            position_field = self.SM.get_observation("location")
            X,Y,Z = self.CognitiveMap.get_layer(0,"average",position_field)#currently_visible
            #Xa,Ya,Za = self.CognitiveMap.get_layer(2,"average")
            #print(len(Xa))
            #print(Y)
            X_list = X.flatten().tolist()
            Y_list = Y.flatten().tolist()
            Z_list = Z.flatten().tolist()
            #To vectorise this make all coordinates centered to agent
            X_list = X_list - position[0]
            Y_list = Y_list - position[1]

            d_list = np.sqrt(X_list**2+Y_list**2)
            max_d = np.max(d_list)
            min_d = np.min(d_list)
            #Cosine similarity of current movement and vectors from agent to points
            heading_vector = np.array([0.0,0.0])
            heading_amplitudes = 0
            heading_counts = 0
            
            move_vector = np.array([0.0,0.0])#Vector pointing away from some direction not wanted to visit
            move_amplitudes = 0#How badly the agent wants to go away from that direction
            move_counts = 0

            unknowns_vector = np.array([0.0,0.0])
            rebellors = []
            local_state = 0
            for x,y,z,d in zip(X_list,Y_list,Z_list,d_list):#First determine vision vector and gather rebellers
                
                if z == None or np.abs(z)<= 0.1:
                    unknowns_vector = unknowns_vector+np.array([x,y])/d

                #elif z <= 0.1 and z> 0:#No effect in the current cell
                    #pass
                elif d <= min_d:
                    local_state = z
                elif z > 0:#Rebelling cell. Sum unit vectors weighted by distance factor
                    #print(f"Rebelling point {np.array([x,y])/(d)}")
                    rebellors.append([x,y,z,d])
                    
                else:#Atractive cell. Sum unit vectors toward areas that are of intrest
                    #print(f"Atracting point {np.array([x,y])/(d)}")
                    heading_vector = heading_vector+(np.array([x,y])/d)*0.7/d#*np.abs(z)
                    heading_amplitudes += np.abs(z)#*0.7/d#Large z close by gets small value as the step should be small (d/max_d)*np.abs(z)
                    heading_counts += 1
            if np.all(heading_vector == 0):#Nothing to atract
                d_unknowns_vector = np.sqrt(unknowns_vector[0]**2+unknowns_vector[1]**2)
                unknowns_vector = unknowns_vector/d_unknowns_vector
                heading_vector = unknowns_vector#current_move
                heading_dir = (np.degrees(np.arctan2(heading_vector[1],heading_vector[0]))+ 360) % 360 
            else:
                heading_amplitudes /= heading_counts
                heading_vector_d = np.sqrt(heading_vector[0]**2+heading_vector[1]**2)
                heading_vector = heading_vector/heading_vector_d
                heading_dir = (np.degrees(np.arctan2(heading_vector[1],heading_vector[0]))+ 360) % 360 

            if rebellors == []:
                #print(f"No rebellors {heading_dir}")
                return None,None,heading_dir
            else:
                rebel_vector = np.array([0.0,0.0])
                rebel_amplitude = 0

                for x,y,z,d in rebellors:
                    similarity = (heading_vector[0]*x+heading_vector[1]*y)/d#Cosine similarity with heading vector lenght = 1
                    if similarity >= 0.8:#Nudging effect
                        rebel_vector = rebel_vector-(np.array([x,y])/d)*0.5/d*(similarity-0.79)/0.2

                    elif similarity <= -0.6: #forcing effect
                        rebel_amplitude += np.abs(z*(0.7/d)*(similarity-0.59)/0.4)
                #print(f"amplitudes {rebel_amplitude/len(rebellors)} {heading_amplitudes}")
                move_amplitudes = rebel_amplitude/len(rebellors)+heading_amplitudes+local_state #was max between this and 0
                move_vector = heading_vector+rebel_vector/len(rebellors)
            
            move_vector_d = np.sqrt(move_vector[0]**2+move_vector[1]**2)
            move_vector = (move_vector/move_vector_d)
            
            move_dir = (np.degrees(np.arctan2(move_vector[1],move_vector[0]))+ 360) % 360
            
            return move_dir, move_amplitudes, heading_dir
        if False:
            position = self.agent.coordinates
            position_field = self.SM.get_observation("location")
             #Done to get the index of grid where the agent currently is
            #rounded_position_agent = np.round(position * 2) / 2 
            #x_agent = np.where(X[0,:] == rounded_position_agent[0])[0][0]
            #y_agent = np.where(Y[:,0] == rounded_position_agent[1])[0][0]
            X,Y,Z = self.CognitiveMap.get_layer(0,"average",position_field)
            X_list = X.flatten().tolist()
            Y_list = Y.flatten().tolist()
            Z_list = Z.flatten().tolist()
            #To vectorise this make all coordinates centered to agent
            X_list = X_list - position[0]
            Y_list = Y_list - position[1]
            d_list = np.sqrt(X_list**2+Y_list**2)
            max_d = np.max(d_list)
            min_d = np.min(d_list)

            stationary_atraction = 0#The atraction value of the closest cell if it exists

            heading_vector = np.array([0.0,0.0])
            heading_amplitudes = 0
            heading_counts = 0
            
            move_vector = np.array([0.0,0.0])
            move_amplitudes = 0
            move_counts = 0
            #Go through all points
            for x,y,z,d in zip(X_list,Y_list,Z_list,d_list):
                
                if z == 0 or d <= 0:#No effect
                    pass
                elif z > 0:#Rebelling cell. If the cell is the current cell it effects
                    #print(f"Rebelling point {np.array([x,y])/(d)}")
                    move_vector = move_vector+np.array([x,y])/(d)#Add vector to move vectors
                    move_amplitudes += z
                    move_counts += 1
                elif d == min_d:#Must be negative z at this point
                    stationary_atraction = np.abs(z)
                else:#Atractive cell. If current cell is atractive it doesnt account for movement
                    #print(f"Atracting point {np.array([x,y])/(d)}")
                    heading_vector = heading_vector+(np.array([x,y])/d)#*np.abs(z)
                    heading_amplitudes += np.abs(z)#Large z close by gets small value as the step should be small (d/max_d)*np.abs(z)
                    heading_counts += 1

            #Normalise everything first
            #if stationary atraction is something else than zero the heading amplitude needs to be larger to effect
            #Currently positives account for move and negatives account for looking. Change so that the incoming data holds full arrays for both
            #Also consider effecting the movement by gradient
            #print(move_vector)
            #print(heading_vector)
            #IF move vector is 0,0 it is because there is no rebellors or there happens to be symmetry. 
            if np.all(move_vector == 0):
            #IF heading vector is 0,0 return None,None,None So nothing changes
                if np.all(heading_vector == 0):
                    #print("all zero")
                    return None, None, None
            
                else:
                    
                    heading_amplitudes /= heading_counts
                    heading_vector_d = np.sqrt(heading_vector[0]**2+heading_vector[1]**2)
                    heading_vector = heading_vector/heading_vector_d
                    heading_dir = (np.degrees(np.arctan2(heading_vector[1],heading_vector[0]))+ 360) % 360 
                    
                    #else if heading amplitude is creater than stationary atraction use heading as movement and heading and its amplitude as step size
                    if stationary_atraction <= heading_amplitudes:
                        #print(f"Movement zero {heading_dir} {heading_amplitudes} {heading_dir}")
                        return heading_dir,heading_amplitudes,heading_dir
                    #If its not creater return None, 0 , heading
                    else:
                        return None,0,heading_dir

            #if move vector is not 0,0 substract stationary atraction from it and limit the result between 0 and 1
            else:
                move_amplitudes /= move_counts
                move_vector_d = np.sqrt(move_vector[0]**2+move_vector[1]**2)
                move_vector = move_vector/move_vector_d
                move_dir = (np.degrees(np.arctan2(move_vector[1],move_vector[0]))+ 360) % 360 
            #If heading vector is 0,0 return move vector, move amplitude , move vector
                if np.all(heading_vector == 0):
                    #print(f"Heading zero {move_dir} {move_amplitudes} {heading_dir}")
                    return move_dir, move_amplitudes, move_dir
                else:
                    heading_amplitudes /= heading_counts
                    heading_vector_d = np.sqrt(heading_vector[0]**2+heading_vector[1]**2)
                    heading_vector = heading_vector/heading_vector_d
                    heading_dir = (np.degrees(np.arctan2(heading_vector[1],heading_vector[0]))+ 360) % 360 
                    if stationary_atraction <=heading_amplitudes:
                        #move_amplitudes = (move_amplitudes+heading_amplitudes)
                        move_vector =move_vector+heading_vector
                        move_vector_d = np.sqrt(move_vector[0]**2+move_vector[1]**2)
                        move_vector = move_vector/move_vector_d
                        move_dir = (np.degrees(np.arctan2(move_vector[1],move_vector[0]))+ 360) % 360 
                    #print(f"Both non zero {move_dir} {move_amplitudes} {heading_dir}")
                    return move_dir, move_amplitudes, heading_dir
            #If heading vector is not 0,0 check is its amplitude creater than stationary atraction.
            #If it is sum move and heading vectors and normalise and same for the amplitude. Return this modified move and amplitude and the heading vector
            #If its not return move, move amplitude and heading


        if False:
            #Compatiple with control variable setup. Works sub optimally
            position = self.agent.coordinates
            position_field = self.SM.get_observation("location")
            #print(position_field)
            X,Y,Z = self.CognitiveMap.get_layer(0,"average",position_field)
            #print(X[0,0])
            #print(Y[0,0])
            #print(Z)
            #print(position)
            #print(self.agent.heading)
            rounded_position = np.round(position * 2) / 2 
            #print(rounded_position)
            #print(X[0,:])
            #print(Y[:,0])
            x_index = np.where(X[0,:] == rounded_position[0])[0][0]#Done to get the index of grid where the agent currently is
            y_index = np.where(Y[:,0] == rounded_position[1])[0][0]
            Z[y_index,x_index] = 2 #Set the grid cell high where the agent currently is

            #Get the local area
            X = X[y_index-1:y_index+1,x_index-1:x_index+1]
            Y = Y[y_index-1:y_index+1,x_index-1:x_index+1]
            Z = Z[y_index-1:y_index+1,x_index-1:x_index+1]

            #Get the most atractive points indexes
            min_y, min_x = np.unravel_index(np.argmin(Z), Z.shape)
            #Atraction point
            ax = X[min_y, min_x]
            ay = Y[min_y, min_x]
            #print(f"atractive x {ax} atractive y {ay}")
            # Compute direction vector
            direction = np.array([ax - position[0], ay - position[1]])

            # Normalize to unit vector
            norm = np.linalg.norm(direction)
            #print(f"Atraction vector is {direction/norm}")
            self.atraction_degrees = None
            if norm != 0:
                atraction_vector = direction/norm
                #self.SM.latest_heading_field([ax,ay])#Make a observation out of the atracting point
                atraction_degrees = (np.degrees(np.arctan2(atraction_vector[1],atraction_vector[0]))+ 360) % 360 
                #print(self.atraction_degrees)
                #print(atraction_vector)
                #print("New direction to head determined")
                return atraction_degrees,1,atraction_degrees
            else:
                #print("No new direction to head determined")
                return self.agent.controls
            #print(x_index)
            #print(y_index)




    def process_fields(self, fields):
        '''Removes uncertain bits of information based on z value '''
        # Initialise a empty list for positions in fields
        positions = []

        # Go through all input fields to gather all unique positions
        for field_index, field in enumerate(fields):
            field_positions = field.getflat('position')#Flat list of values used to align by
            positions.extend(field_positions)

        #Drop dublicates
        positions = list(set(positions))

        #Loop through all unique positions
        for position in positions:
            #Get value for each input field in given position key
            #print(position)
            position_values = [field[position] for field in fields]#For those fields that doesnt contain anything for this key return None
            #There is more thant 2 numerical values
            if sum(1 for x in position_values if x is not None) >= 2:
                #Get the indexes of fields containing values that are not None for this position
                non_none = [(i, val) for i, val in enumerate(position_values) if val is not None]
                #What is the index of the field with the maximum value
                max_index, _ = max(non_none, key=lambda x: x[1])
                #Gather other indexes
                other_indexes = [i for i, _ in non_none if i != max_index]
                #Set the other values to zero
                for index in other_indexes:
                    fields[index][position] = 0.0
        return fields

    def points_to_grids_fast(Self, arr, decimals=None):
        #Takes in N,3 shaped numpy array where the order is X,Y,Z
        #Each x,y appears only once.
        # Returns X,Y,Z as 2D arrays
        x, y, z = arr[:,0], arr[:,1], arr[:,2]
        if decimals is not None:
            xr, yr = np.round(x, decimals), np.round(y, decimals)
        else:
            xr, yr = x, y
        x_vals = np.unique(xr)
        y_vals = np.unique(yr)
        nx, ny = len(x_vals), len(y_vals)
        order = np.lexsort((xr, yr))  # sort by Y then X
        X2 = x[order].reshape(ny, nx)
        Y2 = y[order].reshape(ny, nx)
        Z2 = z[order].reshape(ny, nx)
        return X2, Y2, Z2

    def create_snapshot(self):
        '''This is called on memory systems update by the agent. When long term memory starts to work this function 
        creates and gets the stimulus scores for sensory data, determine in the agent is going to add the data into the map and use it in long term memory'''
        #Construct new snap shot based on primitives (STM) labels 0 = position, 1= heading, 2= walls, 3= agent element, 4=object element, 5= visually seen opening, 6= touchfield, 
        #Add fields format is label, field as tuple of x,y,z and boolean is it a atractor
        self.snapshot = self.SM.get_observation()
        #print(f"snapshot lenght {len(self.snapshot)}")
        #TO DO make sure cognitive map can also handle vectors at least in get layer it cant
        current_controls = self.agent.controls#Current movement direction, current movement amplitude, current heading direction (direction of where it looks)
        vectorised_controls = [math.cos(math.radians(current_controls[0])),math.sin(math.radians(current_controls[0])),current_controls[1],math.cos(math.radians(current_controls[2])),math.sin(math.radians(current_controls[2]))]
        vector = self.agent.needs+vectorised_controls
        vector = [round(v, 2) for v in vector]+[self.encoder]

        #CHANGE THE TIME FROM A INTEGER TO SOME HOW REFLECT TIME SPANS
        #SO THAT IT WOULD BE FOR EXAMPLE A WAVE THAT CAN BE USED GENERALLY. MAKE THE CHANGES ALSO TO LONGTERM PART SO THE PATTERN IS HANDLED CORRECTLY
        self.encoder += 1
   
        old_observations = self.old_snapshots
        self.old_snapshots = {}
        #Get stimulus and its amplitude for observations
        total_stimulus = 0.0 #between 0 and 1 the total stimulus in observations. Can go over, calculated by summing up all snapshot stimuluses
        total_counts = 0
        for obs in self.snapshot:
            #print(obs.type)
            #Stimulus to map
            stimulus = 0
            obs_label = obs.type
            if obs_label in old_observations:#This observation has been seen
                #stimulus measurement for a observation with another observation
                old_obs = old_observations[obs_label]
                stimulus += old_obs.measureStimulus(obs)
                #print(stimulus)
            else:#New observation 
                stimulus += 1
            self.old_snapshots[obs_label] = obs
            #print(stimulus)
            total_stimulus += stimulus
            total_counts += 1
            
            #ROLE SETTING EVENTUALLY DONE BY DETERMINE
            if obs.type == "SM-visual-open-position-value":#Food observation condition is => obs.type == "SM-visual-3-position-value"
                if "role" in obs.type:
                    obs["role"] = -1
                else:
                    obs.add_label("role",-1)
            else:
                if "role" in obs.type:
                    obs["role"] = 1
                else:
                    obs.add_label("role",1)
            
            if "stimulus" in obs.type:
                obs["stimulus"] = stimulus
            else:
                obs.add_label("stimulus",stimulus)
            #print(self.CognitiveMap.measureStimulus(obs, 0))
            #cont = obs.getcontent()
            #print(cont[1])
        
        recalls = self.LTM.receive_snapshot(self.snapshot, vector)
        #Handle map change stimulus
        old_map = self.CognitiveMap.get_layer(0,"average")

        if recalls is not None:
            #print("Recalls work")
            #((point_memory[1],-1,('LTM','self','location'),1))#point stack, role,new label, stimulus point_stack = np.column_stack((X, Y, Z)) shape N,3
            for recall in recalls:
                
                X,Y,Z= self.points_to_grids_fast(recall[0])
                recalled_memory = TypeLabel(recall[2][0], recall[2][1], recall[2][2],["position", [X,Y]], ["value", Z])
                recalled_memory.add_label("role",recall[1])
                self.snapshot.append(recalled_memory)
                

        #Check expectation stimulus
        #Check vector stimulus

        self.CognitiveMap.experience(self.snapshot,0,"sum",iterate = 1)

        map_stimulus = 0
        if old_map is not None:
            map_stimulus = self.CognitiveMap.measureStimulus(old_map, 0)
            total_stimulus /= total_counts
            total_stimulus += map_stimulus
            #total_stimulus /= 2

        #Figure out how the vector information is handled on the map and what is the method of determining actions using the controls
        total_stimulus /= total_counts
        

        #NEXT CHECK HOW THE VECTOR DIFFERS AND HOW THE EXPECTATIONS 
        #print(f"Total stimulus of the observations {total_stimulus}")
        #Decrease boredom if there is stimulus
        k_relief=0.00192#Full stimulus makes to go from 1 to 0 in two minutes with tick size 1/30 s
        self.agent.needs[2] -= k_relief * (total_stimulus-0.1)              # exponential decay k_relief=0.00192
#does not get bored and does not move
        #Increase cognitive fatigue
        MLC = 0.4#Critical mental load capacity from full capacity (1)
        beta=1.3
        mental_fatigue_rate=0.0000304#Fatique reaches 1 in 45 minutes with 1/30 s ticks


        #THINKING INTENSITY AND EXPERIENCING ETC ARE OING TO BE MOVED IN TO DETERMINE WHEN LONG TERM MEMORY IS INCLUDED
        #TO DO: determine how to measure the amount of thinking used for hunger also
        thinking_intensity = 0#Amplitude of thinking intensity 
        cognitive_load = (len(self.snapshot)/7+total_stimulus+thinking_intensity)/3#First term based on 7+-2 rule so 7 things is the normal maximum
        overload = max(0.0, cognitive_load - MLC)#How much over the MLC the load goes
        if overload > 0:
            self.agent.needs[4] += mental_fatigue_rate * (overload ** beta)

        #Get memories based on the map and observations
        
        #Update map with snap shot (STM)
        #imput format for experience is [layer 0 data, layer 1 data, ...]
        #What is added to layer, layer id, how to handle layer manipulation and does it iterate timesteps
        #Add experience for expectations !!!!!!!!!!!

        #TO DO physicals safety debends on unknowns in the map when memories are accounted for and from large surprises.

        #TO DO mental safety debends on unknowns in the thinking process

        #Update longterm memory using the observations if not already done

        #Update hunger 
        #TO DO: determine how to measure the amount of thinking 
        #self.agent.needs[1] += (0.75*amount from maximum)/(151.2*3600)/30 #CHANGE TO HUNGER CAUSED BY THINKING
        
        
        

class SensoryMemory:    
    def __init__(self, agent):
        self.agent = agent
        self.grid_measure = 3 #in meters
        self.grid_spacing = 0.5#in meters

        #measure of 5 meters with spacing of 0.5meters should give out 10x10 local grid and by accounting for the center it is 11x11 grid that dont have coordinates as of yet
        self.local_grid = np.meshgrid(np.arange(int(self.grid_measure/self.grid_spacing)+1), np.arange(int(self.grid_measure/self.grid_spacing)+1))
        #print(self.local_grid)
        self.local_x = (self.local_grid[0] -self.grid_measure) * self.grid_spacing  # Offset by 6 to center the grid
        self.local_y = (self.local_grid[1] - self.grid_measure) * self.grid_spacing  # Offset by 6 to center the grid
        #print(self.local_x)
        #labels 0 = position, 1= heading, 2= walls, 3= agent element, 4=object element, 5= visually seen opening, 6= touch field, 7=last heading field
        self.observations = []
        self.labels = []
        self.clear_sensory_memory()
        self.update_sensory_memory()
        '''Real implementation in a robot should take advantage of the memory and measurable features to distinguish objects so ltm gets similarly seperated labels'''
        

    def field_activations(self, field_coordinates, point, sigma=0.1):
        '''field coordinates x,y that is a numpy meshgrid containing values for each field point.
        point is a numpy array of one x,y
        '''
        max_d = np.sqrt(2*self.grid_spacing**2)
        distances = max_d-np.sqrt((field_coordinates[0] - point[0])**2 + (field_coordinates[1] - point[1])**2)#np.linalg.norm(diff, axis=0)#*direction
        
        mask = (distances >= 0.0)
        z = np.zeros_like(field_coordinates[0])
        z[mask] = 2*distances[mask]/(2*max_d)
        #z = np.exp(-distances**2 / (2 * sigma**2))
        return z
        
        
    def grid_line_activation(self,X, Y, start_x, start_y, end_x, end_y):
        """
        Compute grid activations near a finite line segment.

        Args:
            X, Y: 2D arrays of grid coordinates (from meshgrid), compensated so that end point is at origin.
            start_x, start_y, end_x, end_y: Coordinates of the line segment.
        Returns:
            A 2D array Z with activations (same shape as X and Y).
        """
        
        AB_x = start_x-end_x 
        AB_y = start_y-end_y

        BE_x = X.copy()-start_x
        BE_y = Y.copy()-start_y

        AE_x = X.copy()-end_x
        AE_y = Y.copy()-end_y
        
        AB_BE = AB_x*BE_x+AB_y*BE_y #2D array of dot products
        AB_AE = AB_x*AE_x+AB_y*AE_y

        sign1 = np.sign(AB_BE)
        sign2 = np.sign(AB_AE)
        

        d_AB = np.sqrt(AB_x**2+AB_y**2)
        d = abs(AB_x*AE_y-AB_y*AE_x)/d_AB
        #d_B = np.sqrt((start_x-X)**2+(start_y-Y)**2)  & (d_B <= max_d)
        # Create mask: 1 where signs differ or either is zero, 0 otherwise
        max_d = 0.25#np.sqrt(2*self.grid_spacing**2) THIS VALUE NEEDS TO BE SUFFICIENTLY SMALL TO ACCOUNT FOR DISTANCE REFRACTION THROUGH WALLS
        mask = (
            ((sign1 != sign2) & (d <= max_d)) #|
            #((sign1 == 0) & (d <= max_d)) |
            #((sign2 == 0) & (d <= max_d))
        )
        Z = np.zeros_like(X)
        Z[mask] = d[mask]/max_d
        return Z
    
              

    def combine_fields(self, fields, sum_fields = False):
        """
        Combines multiple fields into a common grid, taking the maximum z-value at each (x, y) coordinate.
        
        Parameters:
            fields (list of lists): [[x1, y1, z1], [x2, y2, z2], ...]
            Each xi, yi, zi are 2D numpy arrays of the same shape per field, but different fields may have different shapes.
        
        Returns:
            X_common, Y_common, Z_common (np.meshgrid, np.meshgrid, np.ndarray):
            The combined grid with the highest z-values assigned.
        """
        if not fields:
            return None, None, None
        
        # Gather all x, y, and z values from fields (flatten to 1D arrays)
        all_x = np.concatenate([field[0].ravel() for field in fields])  # 1D array of all x values
        all_y = np.concatenate([field[1].ravel() for field in fields])  # 1D array of all y values
        all_z = np.concatenate([field[2].ravel() for field in fields])  # 1D array of all z values
        
        # Determine global min/max for x and y
        min_x, max_x = np.min(all_x), np.max(all_x)  # Find min/max x values
        min_y, max_y = np.min(all_y), np.max(all_y)  # Find min/max y values
        
        # Compute the smallest step size (grid resolution) based on unique differences in x and y values
        #x_diffs = np.unique(np.diff(np.sort(all_x)))  # Unique sorted x differences
        #y_diffs = np.unique(np.diff(np.sort(all_y)))  # Unique sorted y differences
        #Fields[0]= first field, fields[0][0]= first field X, fields[0][0][0]=first fields X and first row (y is row)
        step_x = fields[0][0][0][1]-fields[0][0][0][0]#np.min(x_diffs[x_diffs > 0]) if x_diffs[x_diffs > 0].size > 0 else 1  # Smallest nonzero x step
        step_y = fields[0][1][1][0]-fields[0][1][0][0]#np.min(y_diffs[y_diffs > 0]) if y_diffs[y_diffs > 0].size > 0 else 1  # Smallest nonzero y step
        
        # Generate common grid spanning all x and y values using calculated step size
        x_common = np.arange(min_x, max_x + step_x, step_x)  # 1D array of common x values
        y_common = np.arange(min_y, max_y + step_y, step_y)  # 1D array of common y values
        X_common, Y_common = np.meshgrid(x_common, y_common)  # 2D grids of x and y values
        
        # Initialize Z_common with very low values, matching the shape of X_common and Y_common
        Z_common = np.full_like(X_common, fill_value=0.0)  # Initialize with -inf for max comparison
        
            # Assign the highest z-value at each (x, y) location from all fields
        for x, y, z in zip(all_x, all_y, all_z):
            idx_x = np.searchsorted(x_common, x)  # Find closest x index
            idx_y = np.searchsorted(y_common, y)  # Find closest y index
            if not sum_fields:
                Z_common[idx_y, idx_x] = max(Z_common[idx_y, idx_x], z)  # Assign max value
            else:
                Z_common[idx_y, idx_x] += z

        if sum_fields:
            max_z = np.max(Z_common)
            Z_common = Z_common/max_z
        
        return X_common, Y_common, Z_common  # 2D arrays with combined x, y, and max z values

    def new_agent_heading_field(self):
        #Heading field based on agents heading vector
        sigma = 0.5
        position = self.agent.coordinates#Numpu array x,y
        # Round to the nearest multiple of 0.5
        rounded_position = np.round(position * 2) / 2#Numpu array x,y with accuracy of 0.5m
        heading_angle_degrees = self.agent.heading
        heading_angle_radians = np.radians(heading_angle_degrees)

        # Calculate the x and y components of the unit vector
        heading_x = np.cos(heading_angle_radians)/2+position[0]#x component of heading unit vector at agent position
        heading_y = np.sin(heading_angle_radians)/2+position[1]#y component of heading unit vector at agent position

        transformed_x = self.local_x+rounded_position[0]#Local field x components transformed to agents rounded position
        transformed_y = self.local_y+rounded_position[1]#Local field y components transformed to agents rounded position
        
        transformed_z = self.field_activations([transformed_x,transformed_y], [heading_x,heading_y], sigma)
        #self.heading_field = transformed_x,transformed_y,transformed_z #All are NxN numpy arrays with x, y or z components
        self.observations.append(TypeLabel("SM", "self", "heading",["position", [transformed_x,transformed_y]], ["value", transformed_z]))
        self.labels.append("SM-self-heading-position-value")
        #S = TypeLabel("SM", "self", "heading",["position", [transformed_x,transformed_y]], ["value", transformed_z])

        #(transformed_x,transformed_y,transformed_z)


    def visual_heading_field(self, points):
        """
        Normalizes a list of (x, y) coordinates by translating them to the given center and scaling by the max distance.
        creates a set of activation
        
        Parameters:
            coordinates (list of np.arrays): List containing x and y as numpy arrays.
            center (tuple): The center point (x, y) used for translation.
        
        Returns:
            normalized_coordinates (list of np.arrays): List containing normalized x and y numpy arrays.
        """
        sigma = 0.1#This walue is 0.1 units smaller than others intentionally
        
        center = self.agent.coordinates
        #Get the grid spacing compatiple position of the agent
        rounded_position = np.round(center * 2) / 2 
        # Translate all points to be centered around the agents actual coordinates
        translated = [coord - center for coord in points]
        
        # Compute distances from the agent to the point
        distances = np.array([np.linalg.norm(coord) for coord in translated])
        
        # Find the maximum distance for normalization
        max_distance = np.max(distances)#-self.agent.sideLenght#.radius#Anything closer than agents radius is 0 and everything max lenght away has the effect of 1
        #if max_distance <= 1.0:
            #max_distance = 1.0
        
        key_fields = []
        transformed_x = self.local_x+rounded_position[0]#Transform the 0,0 centered local field to be centered in the closest grid cell around the agent
        transformed_y = self.local_y+rounded_position[1]
        
        #Loop throuh all visible points and distances
        for (x,y),d in zip(translated,distances):#zip(translated, distances):
            #Skip points where distance is too close
            if d <= 1:#self.grid_spacing:#self.agent.sideLenght:#radius:self.agent.sideLenght
                continue
            
            #Maximum distance has the effect of 1, anything at or closer to radius has the effect of 0
            effect = (d-self.agent.sideLenght)/max_distance
            #X and y are originally centered at agent position.
            #These are first transformed to have lenght 1 with the same center.
            #Finally those are transformed to same coordinate system as the field
            if d >= 1:
                xu = (x/d)+center[0]
                yu = (y/d)+center[1]
            else:
                xu = (x)+center[0]
                yu = (y)+center[1]
            #Calculate the activations for the field centered close to agent
            transformed_z = self.field_activations([transformed_x,transformed_y], [xu,yu], sigma)#,center,-1)
            #transformed_z = transformed_z#*nd
            #Calculate field activation for each point and used to multiply by the effect
            key_fields.append([transformed_x,transformed_y,transformed_z])

        
        if len(key_fields) > 0:#Can be handled in this manner as if memory is asked to give out a field that does not exist it returns a empty field
            #Compine all activation fields to one field
            key_field_x,key_field_y,key_field_z = self.combine_fields(key_fields)#sum_fields = False
            #Translate local fields to enviroments coordinates
    
            #key_field_x=key_field_x+rounded_position[0]
            
            #key_field_y=key_field_y+rounded_position[1]
            #self.observations['5'] = Field(key_field_x,key_field_y,key_field_z, main="SM", sensor_type="visual", object_label="5")
            if "SM-visual-opening-position-value" in self.labels:
                index = self.labels.index("SM-visual-opening-position-value")
                self.observations.pop(index)
                self.labels.pop(index)
            self.observations.append(TypeLabel("SM", "visual", "opening",["position", [key_field_x,key_field_y]], ["value", key_field_z]))
            self.labels.append("SM-visual-opening-position-value")
            #S = TypeLabel("SM", "vision", "wall", ["position", ["X", "Y"]], ["value", "V"])


    def compute_empty_space_activation(self, border_points):
        """
        Given a center point and border points, compute the empty space activation map on grid.
        
        Args:
        - center: Tuple (cx, cy), center of the observation.
        - border_points: List of tuples [(x1, y1), ..., (xn, yn)], endpoints of lines.
        - grid_spacing: Spacing between grid cells.
        
        Returns:
        - X, Y: Meshgrid of coordinates
        - Z: Activation map (same shape as X and Y)
        """

        center = self.agent.coordinates
        # Align center
        #print(border_points)
        #print(f"Max at beginning {np.max(border_points[:, 0])} {np.max(border_points[:, 1])}")
        all_points = border_points
        all_points.append([np.float64(center[0]), np.float64(center[1])])
        all_points = np.array(all_points)
        #print(f"Max at rounded {np.max(rounded_points[:, 0])} {np.max(rounded_points[:, 1])}")
        # Gather all rounded coordinates (center + points)
        all_rounded_x = np.round(all_points[:,0]*2)/2
        all_rounded_y = np.round(all_points[:,1]*2)/2
        min_x = np.min(all_rounded_x)-self.grid_spacing
        max_x = np.max(all_rounded_x)+self.grid_spacing
        min_y = np.min(all_rounded_y)-self.grid_spacing
        max_y = np.max(all_rounded_y)+self.grid_spacing

        # Build grid
        x_vals = np.arange(min_x, max_x + self.grid_spacing, self.grid_spacing)
        y_vals = np.arange(min_y, max_y + self.grid_spacing, self.grid_spacing)
        #print(f"X and Y values {x_vals} {y_vals} ")
        #print(f"Center {center}")
        #EVERYTHING IS IN ORDER SO FAR
        X, Y = np.meshgrid(x_vals, y_vals, indexing="ij")
        X = X.T  # Transpose for consistency
        Y = Y.T
        #Z = np.zeros_like(X)#Field of view activations

        #P_D = np.zeros_like(X)#Endpoint edges
        #Gather all activation fields of emptynes and observations
        Z_list = []
        PD_list = []
        for point in border_points:
            Z_list.append(self.grid_line_activation(X,Y, point[0], point[1], center[0], center[1]))
            PD_list.append(self.field_activations([X, Y], [point[0], point[1]]))
        #print(P_D)
        
        PD_list.append(self.field_activations([X, Y], [center[0], center[1]]))
        #From each individual field pick the maximum for each array position
        Z =np.maximum.reduce(Z_list)
        P_D = np.maximum.reduce(PD_list)
        
        #Substract the observations from the emptyness to handle boarder and limit to 0
        #print(X[0,:])
        #print(Y[:,0])
        #print(Z)
        #print(P_D)
        #Z = Z#-P_D
        mask = (P_D > 0)
        Z[mask] = Z[mask]-0.5*P_D[mask]#0.0
        
        #print(Z)
        #if any(isinstance(z, list) and z for z in Z):#Possibly awoids empty fields when plinded? 
        if "SM-visual-open-position-value" in self.labels:
            index = self.labels.index("SM-visual-open-position-value")
            self.observations.pop(index)
            self.labels.pop(index)
        self.observations.append(TypeLabel("SM", "visual", "open",["position", [X,Y]], ["value", Z]))
        self.labels.append("SM-visual-open-position-value")
        

    def new_position_field(self):

        sigma = 0.1
        position = self.agent.coordinates#Numpu array x,y
        # Round to the nearest multiple of 0.5
        rounded_position = np.round(position * 2) / 2#Numpu array x,y with accuracy of 0.5m

        transformed_x = self.local_x+rounded_position[0]#Local field x components transformed to agents rounded position
        transformed_y = self.local_y+rounded_position[1]#Local field y components transformed to agents rounded position
        #print(transformed_y)
        transformed_z = self.field_activations([transformed_x,transformed_y], [position[0],position[1]], sigma)
        #print(transformed_z)
        #self.position_field = transformed_x,transformed_y,transformed_z #All are NxN numpy arrays with x, y or z components
        #self.observations['0'] = Field(transformed_x,transformed_y,transformed_z, main="SM", sensor_type="self", object_label="0")
        if "SM-self-location-position-value" in self.labels:
            index = self.labels.index("SM-self-location-position-value")
            self.observations.pop(index)
            self.labels.pop(index)
        self.observations.append(TypeLabel("SM", "self", "location",["position", [transformed_x,transformed_y]], ["value", transformed_z]))
        self.labels.append("SM-self-location-position-value")
        #S = TypeLabel("SM", "vision", "wall", ["position", ["X", "Y"]], ["value", "V"])

        #(transformed_x,transformed_y,transformed_z)

    def new_touch_field(self, touch_point):

        #During movement the agent can end up colliding with objects or with boarders that will register a touch field

        sigma = 0.8
        position = self.agent.coordinates#Numpu array x,y
        # Round to the nearest multiple of 0.5
        rounded_position = np.round(position * 2) / 2#Numpu array x,y with accuracy of 0.5m

        transformed_x = self.local_x+rounded_position[0]#Local field x components transformed to agents rounded position
        transformed_y = self.local_y+rounded_position[1]#Local field y components transformed to agents rounded position
        
        transformed_z = self.field_activations([transformed_x,transformed_y], [touch_point[0],touch_point[1]], sigma)
        #self.position_field = transformed_x,transformed_y,transformed_z #All are NxN numpy arrays with x, y or z components
        #self.observations['6'] = Field(transformed_x,transformed_y,transformed_z, main="SM", sensor_type="touch", object_label="6")
        if "SM-touch-hit-position-value" in self.labels:
            index = self.labels.index("SM-touch-hit-position-value")
            self.observations.pop(index)
            self.labels.pop(index)
        self.observations.append(TypeLabel("SM", "touch", "hit",["position", [transformed_x,transformed_y]], ["value", transformed_z]))
        self.labels.append("SM-touch-hit-position-value")
        #S = TypeLabel("SM", "vision", "wall", ["position", ["X", "Y"]], ["value", "V"])
        #")
        #print("New touchfield created")

        #(transformed_x,transformed_y,transformed_z)
    
    
    def new_visual_fields(self):

        self.visual_fields = defaultdict(tuple)
        sigma = 0.3


        #Return a dictionary that contains 1 to N keys that contain lists with coordinates where that label is seen. Coordinates are numpy arrays
        #Coordinates are in enviroments coordinates
        visible_points = self.agent.environment.get_visible_section_points(self.agent)
        visual_points = []#List containing all visible points with out labels
        
        #Loop throuh all keys
        for key in visible_points.keys():
            #Get the list containing all the x,y coordinates for the key
            points = visible_points[key]

            key_fields = []
            #Loop throuh all the points for this key
            for point in points:
                #Create the local grid for this point
                #print(f"Current point {point}")
                
                rounded_point = np.round(point * 2) / 2
                
                transformed_x = self.local_x+rounded_point[0]#Local field x components transformed to enviroments coordinates
                transformed_y = self.local_y+rounded_point[1]#Local field y components transformed to points rounded position
                #Calculate the activations for the local field
                transformed_z = self.field_activations([transformed_x,transformed_y], [point[0],point[1]], sigma)#,self.agent.coordinates,1)
                
                key_fields.append([transformed_x,transformed_y,transformed_z])

                visual_points.append([point[0],point[1]])#Capture the coordinates of a observation point in enviroments coordinate system
            
            key_field_x,key_field_y,key_field_z = self.combine_fields(key_fields)#sum_fields = False
            #self.observations[key] = Field(key_field_x,key_field_y,key_field_z, main="SM", sensor_type="visual", object_label=str(key))
            if f"SM-visual-{str(key)}-position-value" in self.labels:
                index = self.labels.index(f"SM-visual-{str(key)}-position-value")
                self.observations.pop(index)
                self.labels.pop(index)
            self.observations.append(TypeLabel("SM", "visual", str(key),["position", [key_field_x,key_field_y]], ["value", key_field_z]))
            #print("Visual opening")
            #print(key_field_x[0,:])
            #print(key_field_y[:,0])
            self.labels.append(f"SM-visual-{str(key)}-position-value")
            #S = TypeLabel("SM", "vision", "wall", ["position", ["X", "Y"]], ["value", "V"])


            #(key_field_x,key_field_y,key_field_z)
        # Convert the NumPy array to a list
        #arr_list = arr.tolist()
        #converted_list = [arr.tolist() for arr in visual_points]
        #print("Agent position")
        #print(self.agent.coordinates)
        #print("Seen points")
        # Pretty print the list
        #pprint.pprint(converted_list)
        #self.visual_heading_field(visual_points)
        self.compute_empty_space_activation(visual_points)
  
                
    def update_sensory_memory(self):
        
        #self.new_agent_heading_field()

        self.new_position_field()
        self.new_visual_fields()

    def clear_sensory_memory(self):
        self.labels = []
        self.observations = [] 

    def get_observation(self, label = None):

        if label == None:
            return self.observations
        else:
            #print(f"Sensory observation get label {label}")
            index = next((i for i, key in enumerate(self.labels) if label in key), None)
            if index is not None:
                return self.observations[index]
            else:
                return None
        










if __name__ == "__main__":
    #manager = Manager()

    # Test environment
    size = (10, 10)
    file_path = r"koti pohjakuva.dxf"
    environment = Environment(file_path,size=size, spacing = 0.5)#File size spacing scale

    # Add elements
    #Element labels start from number 3
    # Change type to controlled when initialising the agent
    element = Element(1, 'box', 'controlled', 180.0, (6, 5.5), environment, 0.2)

    environment.add_element(element)
    static_element = Element(2, 'box', 'static', 0.0, (6, 5), environment, 0.1)
    environment.add_element(static_element)

    #static_element = Element(3, 'box', 'food', 0.0, (3, 5.5), environment, 0.1)
    #environment.add_element(static_element)
    # Run simulation
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        #Execute pending actions
        #Visualise current state of the enviroment
        #Update agents memory systems
        #Determine new pending actions
        environment.update()
        
        environment.clock.tick(30)

    pygame.quit()