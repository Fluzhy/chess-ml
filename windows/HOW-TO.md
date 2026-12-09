# Training your own engine on your PC (the easy way)

You only double-click files. Each one opens a black window that shows progress.
**Don't close a window until it says "Press any key to continue".** (Exception: training,
see step 3.)

## Before you start (one time)

1. **Install GitHub Desktop**: https://desktop.github.com. Open it and sign in with your
   GitHub account (Fluzhy).
2. In GitHub Desktop: **File → Clone repository → `Fluzhy/chess-ml` → Clone**.
   This puts a `chess-ml` folder on your PC (usually in `Documents\GitHub\chess-ml`).
3. Open that folder, then the **`windows`** folder inside it. The files you'll use are there.

## Step 1: `1-setup.bat` (one time, about 10 minutes)

Double-click it. It installs everything it can by itself.

The first time, it will most likely stop and ask you to do **one manual step**: installing
the part that lets the program use your AMD graphics card. It opens two things for you:
- **AMD's web page.** Find the lines that start with `pip install` and copy them.
- **A second black window.** Right-click inside it to paste, press Enter, and wait until
  it's finished (it downloads a few GB). Then close that window.

Double-click `1-setup.bat` **again**. At the end it should mention your
**Radeon RX 9060 XT**. That means it's working.

> If it says Python is missing, it opens the Python download page. Install **Python 3.12**,
> and on the first installer screen tick **"Add python.exe to PATH"**. Then run `1-setup.bat` again.

## Step 2: `2-get-data.bat` (one time, about 15–30 minutes)

Downloads ~2 GB of real chess games and prepares them. When it says **Done**, move on.

## Step 3: `3-train.bat` (several hours)

This is where the engine learns. You'll see lines like:

```
step   2300/60000  ... acc1 0.412 ... eta 215 min
```

- `acc1` = how often it guesses the move a strong player made (it goes up; ~0.45–0.55 is good).
- `eta` = minutes left.
- **You can close the window any time** (or turn off the PC). Double-click `3-train.bat`
  again later and it continues where it stopped.

It's finished when it prints a line starting with **`done:`**.

## Step 4: `4-publish-model.bat` (1 minute)

Puts your trained engine into the app. Then, as the window tells you:
1. Open **GitHub Desktop**. It shows `web/model/model.onnx` as changed.
2. Type a summary, like "My GPU model", then click **Commit to main**.
3. Click **Push origin** (top of the window).

A few minutes later the website, https://fluzhy.github.io/chess-ml/, has your engine. Your
iPhone app updates by itself the next time you open it while connected to the internet.
You may need to close and reopen it once.

## Optional: `5-try-app-on-pc.bat`

Opens the app on your PC with your newest engine, before you publish it. Close the black
window to stop it.

## Good to know

- **What goes online and what doesn't:** only the finished engine file (a few MB) goes to
  GitHub. The downloaded games and training files stay on your PC, in the `data` and `runs`
  folders.
- **Keep a backup** of the `runs` folder (for example on a USB stick or OneDrive). It holds
  your training progress, and it is **not** saved on GitHub.
- **Before pushing, click "Fetch origin" in GitHub Desktop**, in case Claude pushed something
  in the meantime.
