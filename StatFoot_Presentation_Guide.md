# StatFoot — Presentation & Viva Guide

## 1. One-sentence pitch
"StatFoot watches a football video, finds every player, referee and the ball with deep learning, separates the two teams,
maps them onto a top-down pitch, and turns that into heatmaps, formations and match statistics."

## 2. Checklist: the day BEFORE class
- [ ] `data/` contains the three models: `football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt`
- [ ] Start the site (`start.bat`) and check the upload-page badge says all three football models are loaded
- [ ] Run your demo clip in **Express** mode (wide / tactical view, whole pitch visible)
- [ ] Confirm it appears under **Saved analyses**, then open it and press Play
- [ ] Look at the results: do the two teams have different colours? Do the dots on the minimap move with the players? Is the ball tracked for a reasonable share of frames?
- [ ] Screenshot the dashboard and keep a short screen recording as a backup
- [ ] Laptop: plugged in, sleep set to "Never", browser = Chrome or Edge (not the VS Code browser)
- [ ] Keep the terminal running `python server.py` during the talk

## 3. Suggested 5-minute flow
1. **Problem (30 s):** match analysis today needs expensive tracking systems; can a normal video do it?
2. **Pipeline (60 s):** detect -> track -> team split -> pitch mapping -> analytics. Show the pipeline diagram from the README.
3. **Datasets & models (45 s):** three Roboflow Universe datasets (players, ball, pitch keypoints), YOLOv8 models, credit roboflow/sports.
4. **Live demo (90 s):** open the saved analysis -> Overview tab (summary cards) -> Live Replay (minimap, trails, space control) -> Heatmaps tab.
5. **Results & honest limits (45 s):** what worked, what is weaker (ball), what you would improve.
6. **Questions.**

## 4. What to say about each part (plain language)
- **Detection (YOLOv8):** a neural network that draws boxes around players, goalkeepers, referees and the ball.
- **Tracking (ByteTrack):** keeps the same ID on a player from frame to frame.
- **Team split:** looks at the shirt colour of each player and groups them into two teams (clustering); goalkeepers join the nearer team; referees are separate.
- **Pitch mapping (homography):** a keypoint network finds 32 known points on the pitch lines; matching them to the real pitch layout converts pixels into metres, which is what makes the minimap, speed and distance possible.
- **Ball tracking:** the ball is tiny, so the frame is searched in small windows, and a Kalman filter fills the gaps.
- **Analytics:** heatmaps, possession, passes, distance, top speed, formations, and space control (who is nearer to each part of the pitch).
- **Express mode:** analyses only the first 20 seconds and every third frame so it finishes quickly; results are saved so they open instantly.

## 5. Honest limits (say these before they are asked)
- The datasets are small (hundreds of images) and only have boxes, not exact player outlines.
- The ball is the hardest object; possession and pass numbers are only reliable when it is tracked well. The dashboard shows "n/a" instead of guessing.
- Pitch mapping needs enough pitch lines visible; zoomed close-ups can fail.
- Camera-motion tracking between pitch detections can drift a little.
- Formations need at least eight outfield players visible.
- No system is 100% accurate; report measured results, not claims.

## 6. Likely questions and honest answers
**Q: Why deep learning instead of simple colour detection?**
Players overlap, lighting changes and cameras move; a trained detector handles that far better than hand-written rules.

**Q: How did you get the dataset?**
From Roboflow Universe (players, ball, pitch keypoints) via the open-source roboflow/sports project; we credit the authors and checked the licences.

**Q: How accurate is it?**
Give the numbers you measured (detection precision/recall, how often the pitch model succeeds, share of frames where the ball is tracked, team assignment checked on hand-labelled crops). If you did not measure something, say so.

**Q: What did you build yourself?**
The web dashboard, speed modes and saved results, the team colour clustering, goalkeeper/referee handling, ball tracker, formation recognition, analytics, and the integration of the models. Reference code and weights come from roboflow/sports and the Hugging Face model authors.

**Q: Why is the ball weak?**
It is only a few pixels wide and often hidden; the dataset has few ball examples. Fixes: more ball data, higher resolution, a better tracker.

**Q: What is a homography?**
A 3x3 matrix that maps points on one plane (the pitch seen by the camera) to another (the top-down pitch). We estimate it from the detected pitch points.

**Q: Can it work on other sports?**
The design is general, but it needs that sport's pitch layout and a trained model. We focused on football.

**Q: What would you improve?**
More training data, instance masks (SAM) for better foot positions, jersey-number recognition, event detection for shots and fouls.

**Q: Licensing?**
YOLOv8 weights are AGPL-3.0; roboflow/sports code is MIT; datasets are under their Roboflow Universe licences.

## 7. If the demo fails
1. Open the **Saved analyses** entry from the day before.
2. If the site will not start, show the screen recording or screenshots.
3. Explain the pipeline using the README diagram; calm, honest explanations score better than hiding a problem.

## 8. Report sections to include
Problem statement · Related work (roboflow/sports, SoccerNet) · Datasets table (name, link, images, split, classes, annotation type, licence — only numbers you read from the pages) ·
Architecture diagram · Models and training settings · Evaluation table · Results screenshots · Limitations · Future work · References and acknowledgements.
