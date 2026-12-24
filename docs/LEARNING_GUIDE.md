# Learning guide: understand your own project

Read this before presenting. For each part: what it does, why we need it, how it works, where it lives, and what to be able to say.

## The whole system in five sentences
1. NASA images of a sunspot region go in.
2. Python cleans them and measures things such as magnetic tangles.
3. Two models each estimate the next day's strongest flare, and we average them.
4. We saved those answers, and the website shows them.
5. When someone presses "Run the model live", the website asks the Python model to do it again for real.

## 1. Preparing the data
- **What:** matches each image to the right moment, measures it, and marks missing images.
- **Why:** if an image from *after* the flare slipped in, the AI would be cheating.
- **How:** compares each file's time with the recorded observation window, not the folder name.
- **Files:** `solarsight/data.py`, `solarsight/features.py`
- **Be able to say:** "Folder dates in this dataset are unreliable, so we use the metadata. We checked that no image comes from after its window opened."

## 2. The two models
- **What:** decision trees read 114 measurements. A neural network (CNN) looks at small versions of the pictures.
- **Why two:** they make different mistakes, so the average is steadier.
- **How they learn:** they guess, see how wrong they were, adjust, and repeat thousands of times.
- **Files:** `solarsight/models.py`, `scripts/train_trees.py`, `scripts/train_cnn.py`
- **Be able to say:** "We train on the logarithm of brightness, because flares span a million-fold range."

**Why Python?** The main machine-learning tools, PyTorch and scikit-learn, are used from Python. The heavy maths runs in fast compiled code underneath.

**How PyTorch makes a prediction ("inference"):** the image is a grid of numbers. Each layer multiplies and adds those numbers using weights learned in training. The last layer gives two numbers: log brightness and a major-flare score. No learning happens at this stage. `torch.no_grad()` tells PyTorch so, which saves memory.

## 3. Checking it honestly
- **What:** tests on 886 samples from 91 regions the models never saw.
- **Why:** a model can memorise. Only unseen regions show real skill.
- **How:** compares against always giving the same answer (a "baseline").
- **Files:** `scripts/evaluate.py`, `solarsight/metrics.py`, `docs/EXPERIMENTS.md`
- **Be able to say:** "Typical error fell from about 28 times off to about 7 times off. The official error fell 11%."

## 4. The API
- **What:** a waiter between the website and the model. It takes an order and brings back a forecast.
- **Why:** a browser can't run our Python code.
- **How:** FastAPI turns a Python function into a web address:
  ```python
  @app.post("/forecast/example/{case_id}")
  def forecast_example(case_id: str):
      ...
      return run(sample)      # the normal Python forecast
  ```
- **File:** `api/main.py`
- **Try it:** run `uvicorn api.main:app --port 8000`, then open http://127.0.0.1:8000/docs

**The journey of one click:**
1. You press "Run the model live". `web/src/pages/Predict.tsx` calls `api()`.
2. The browser sends a request to the API with the case name.
3. FastAPI checks the name, loads 12 images and calls `forecast()`.
4. The answer returns as JSON, for example `{"flux": 0.000019, "alert": 2}`.
5. React updates the page and compares it with the saved answer.

## 5. The website
- **What:** seven pages made of reusable pieces called components.
- **Why React:** when something changes, such as a slider, only the parts that depend on it redraw.
- **How the charts work:** Recharts turns rows of data into shapes. Moving the mouse finds the nearest point and shows its values.
- **Files:** `web/src/pages/`, `web/src/ui.tsx`
- **Be able to say:** "The flare simulator is a teaching tool based on NOAA's scale. It isn't our model, and the page says so."

## 6. Putting it online
- **Website:** `npm run build` packs it into plain files, and `firebase deploy` uploads them to Google's servers.
- **API:** Render reads `render.yaml`, installs the Python packages and starts the server.
- **Why two places:** Firebase Hosting serves files and can't run our Python model. Render can.
- **Be able to say:** "The free server sleeps, so the first live request is slow. The site still works because the results are saved."

## Ten questions to practise
1. What does your project predict, and for when?
2. Why use a log scale?
3. What is a baseline, and why do you need one?
4. How do you know the model didn't cheat?
5. Why is the official improvement only 11%?
6. Why does it underestimate X-class flares?
7. What is a false positive, and how many did you get?
8. Why combine two models?
9. What happens when I click "Run the model live"?
10. What can your project *not* predict?

Answers are in `docs/JUDGE_GUIDE.md`. Try them aloud in your own words first.
