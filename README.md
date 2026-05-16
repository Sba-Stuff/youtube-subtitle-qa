# YouTube Subtitle QA System - Learn from Videos via RAG


[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A complete pipeline to extract YouTube subtitles, create embeddings using LM Studio, and chat with your video knowledge using Retrieval-Augmented Generation (RAG). Learn from videos without watching them repeatedly.

## Features

- **YouTube Link Extraction** - Extract all video links from a channel's HTML
- **Subtitle Download** - Batch download subtitles using yt-dlp
- **Embedding Creation** - Generate embeddings with LM Studio (local)
- **Dual Database Support** - Choose between Qdrant or ChromaDB
- **RAG Chat** - Ask questions and get answers with source citations
- **GUI & CLI** - Both graphical and command-line interfaces
- **Strict Context Selection** - Optional LLM-based relevance filtering for accurate answers

## Quick Start

### 1. Clone this repo.
1. Its upto you. Either git clone it or donwnload zip and extract somewhere.
2. I recommend you to create separate environment for this project to avoid conflicts with library versioning systems and to avoid your real python installation poisoning.
3. Use my [Python Environment Creator](https://github.com/Sba-Stuff/Powershell-Python-GUI-Environment-Creator) for your convenience.
4. Create / Activate Environment.
5. Change Direcotry to cloned or extracted repository. (cd path/to/th/extracted repo/)
6. Install important libraries
```
python -m pip install openai qdrant-client chromadb numpy Pillow tkinter
``` 

### 2. PreProcessing (Preparing Dataset)
1. Check our ``` 1. Dataset Folder```. Vist your favorite youtuber's channel video tab. scroll to bottom to load all videos as videos load using javascript. (This can be automated in future by using selinium automation to visit some video tab link suppose https://www.youtube.com/@ThioJoe/videos . Automated scroll till more scrolling is not possible, then fetch div with id contents as it contain all video links).
2. Save your YouTube channel's HTML (from browser → inspect → html main tag → right click → edit this as html → ctrl +a (select all) → ctrl + c (copyall) → open notepad → paste → save)
3. See my ```1. Dataset``` folder where i save TheoJoe's Yt-channel (A Tech Guy) video tab html.
4. Use yle.py (Youtube Link Extracter) to extract links and save in txt file. (Please change directory to dataset folder first to run yle.py)
```
python yle.py
```
5. See extracted_links_ThioJo.txt to see the extracted links.
6. Manually check the extracted links and prefix youtube url (i.e replace /watch?v= with https://youtube.com/watch?v=)
7. Rename the extracted links file to ```ytsd.txt``` for convenience.
   
### 3. Subtitle Downloading
1. Copy/replace ```ytsd.txt``` file you copied from above to ```2. Subtitles Downloading``` folder.
2. Download and place [yt-dlp binary](https://github.com/yt-dlp/yt-dlp) ```[yt-dlp.exe]``` in the ```2. Subtitles Downloading``` folder, a software API to download subtitles.
3. For convenience download [ffmpeg binaries](https://www.ffmpeg.org/download.html) ```[ffmpeg]``` (ffmpeg.exe, ffprobe.exe, ffplay.exe) too along with ```yt-dlp.exe``` . This may help you in future.
4. run ```ytsd.bat``` and enter your youtube video links file ```ytsd.txt``` in our example. (please cd to subtitles downloading folder first to run ytsd.bat)
5. This will downloads and place subtitles as files in ```subtitles``` folder.

### 4. Embedding creation and chatting with embeddings.
1. Install LM Studio, Download embedding and chat model on it. We used
```
qwen3.5-0.8b for chat
text-embedding-nomic-embed-text-v1.5@q4_k_m for embedding.
```
```
It is not necessary that you use the same. Youu can use better models. I used these as my laptop is potato (Core i3, 4th gen with 8GB RAM and 120 GB SSD with only  14GB Free Space left).
```
2. Download / load models and Run it on default port. (localhost:1234)
3. Copy paste ```subtitles``` folder you created from step 3 to our ```3. Core``` folder.
4. Its upto you if you require chromadb embeddings or qdrant embeddings. qdrant embeddings are recommended when there are too much files.
5. Please Change Directory (CD) to any of the project folder of your liking.
6. run ```subtitle_qa.py --folder subtitles``` and create embeddings.
7. I am providing both qdrant and chromadb mechanism for embeddings.
8. After creating embeddings, chat with it.
9. I am also providing GUI versions for convenience.
10. Enjoy!!! Use it wisely, do not abuse it. For learning purposes. Chat understand, advanced Youtube video searching mechanism from subtitles embedding for learning.
11. This will help you learn. PRs' are welcomed, criticisms are welcomed. Made with Good Intentions.

### Example Screen Shots
## ChromaDB
<img width="1516" height="1540" alt="image" src="https://github.com/user-attachments/assets/15400644-16aa-458c-8368-74263b9edba8" />


## QdrantDB
<img width="1516" height="1911" alt="image" src="https://github.com/user-attachments/assets/d895fc88-f8e3-4401-94cb-76a14de40577" />

## QdrantGUI (Based on Tkinter)
<img width="1366" height="736" alt="image" src="https://github.com/user-attachments/assets/a302c476-7746-4c94-a122-3319be202021" />


### LICENSE:
MIT. Nothing is illegal. Everything is proposed with good intentions and to make the community grow/learn.
