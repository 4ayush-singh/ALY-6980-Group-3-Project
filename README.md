# Boston Canopy Screening Tool execution steps
1. git clone https://github.com/4ayush-singh/ALY-6980-Group-3-Project.git
2. cd your-repository
3. python -m venv .venv
4. .venv\Scripts\activate.bat (Windows)
5. source .venv/bin/activate (MacOS/Linux)
6. .venv\Scripts\activate.bat (Windows)
7. source .venv/bin/activate (MacOS/linux)
8. pip install -r requirements.txt
9. python prep.py        (builds data/clean/hex_master.geojson from data/raw/)
10. streamlit run app.py



