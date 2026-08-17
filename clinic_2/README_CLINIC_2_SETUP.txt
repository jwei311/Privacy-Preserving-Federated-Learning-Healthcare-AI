CLINIC 2 - BASED ON THE PROVEN-WORKING CLINIC 1 DOCKER SETUP
================================================================

This package intentionally DOES NOT include Clinic 1's private/runtime-specific files:
- data/
- metadata.csv
- model/
- .env

When applying it to the existing Clinic 2 folder on your friend's PC:
1. KEEP the existing Clinic 2 data/ folder.
2. KEEP the existing Clinic 2 metadata.csv.
3. KEEP the existing Clinic 2 model/ folder, containing:
   - clinic_2_model.pth
   - federated_models.pth
4. KEEP/recreate .env with the CENTRAL SERVER PC IP. You can run configure_server_ip.bat.
5. Replace the code/deployment files with the files from this package.
6. Stop/remove the old Clinic 2 container, then rebuild from scratch:
       docker compose down --remove-orphans
       docker rm -f jw-fyp-clinic-2 2>nul
       docker rm -f clinic-2 2>nul
       docker image rm jw-fyp-clinic-2:latest 2>nul
       docker image rm clinic-2:latest 2>nul
       docker compose build --no-cache
       docker compose up

Expected startup log:
[1/2] Starting Clinic 2 Flask backend...
... Flask binds on 0.0.0.0:5002 ...
[2/2] Starting Clinic 2 Streamlit dashboard...

Clinic 2 settings in this package:
- CLINIC_ID: clinic_2
- Flask backend: 5002
- Streamlit dashboard: 8501
- Local checkpoint: model/clinic_2_model.pth
- AKIEC threshold: 0.079176
- MEL threshold: 0.235406
