Steps To Create The Best Results:

1. Login into the cluster using the ssh command. 
2. For my [ team atml_team013 ] our code file is inside the condor_tutorial folder. Change the current directory on the cluster using command: cd condor_tutorial
3. There you can see our executable file task_template.py which is already linked in the mia.sub file which is present in the same folder.
4. We need to submit the job using: condor_submit mia.sub file. 
5. By doing that it will execute the python code inside the job after assigning the required GPU. 
6. The job will run the code and train 50 shadow models and implement the LiRA Approach which gave us the best score on the leaderboard. 


Module Requirements:

python

torch

torchvision

pandas

numpy

scipy

scikit-learn

requests

