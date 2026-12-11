For SCTransNet_Inference.zip and SCTransNet_Infernece_video_comaprison_fix.zip: 

- Inside the models directory extarct the zip of the SCTRAnsNet github repo and rename it to SCTransNet
- Paste the model weights in the weights folder
- Paste the images and video in the images folder and run the following commands for the particular image or video 
- python inference.py --source img.png  --weights weights/SCTransNet_NUAA_NUDT_IRSTD1K.pth.tar (replace with our weights name) 
- python inference.py --source images/  --weights weights/SCTransNet_NUAA_NUDT_IRSTD1K.pth.tar (replace with our weights name)
