# Vercel Deployment Compatibility Audit — IPL Match Analytics Dashboard

## Summary Decision
**Direct deployment of this Streamlit application on Vercel Serverless Functions is NOT reliable for a live faculty presentation.** We preserved `main` (`app.py`, `run.bat`, models, artifacts) untouched and recommend **Streamlit Community Cloud** (free, native, persistent WebSockets) instead.

## Verified Findings

| Check | Measured / Verified Result | Impact on Vercel |
|---|---|---|
| Streamlit version & ASGI API | `streamlit==1.69.0` exposes `st.App` (Starlette ASGI) | Technically mountable on persistent ASGI servers (`uvicorn`), **not** designed for stateless serverless pools |
| Uncompressed runtime stack | **911.7 MB** (`scipy` 218.4 MB, `pyarrow` 177.3 MB, `pandas` 136.8 MB, `plotly` 105.1 MB, `streamlit` 74.6 MB, `numpy` 69.2 MB, `pydeck` 52.2 MB, `scikit-learn` 42.2 MB, `altair` 18.7 MB, `joblib` 3.7 MB, `starlette` 1.2 MB, `uvicorn` 1.3 MB, `models/` 11.0 MB) | **3.6× over** Vercel's standard 250 MB uncompressed serverless limit (requires Large Functions Beta, up to 5 GB, with heavy cold starts) |
| WebSocket duration limit | Vercel Fluid Compute Hobby plan caps max function duration at **300 seconds (5 minutes)** | Active Match Simulator WebSocket connections drop mid-presentation after 5 minutes |
| Session state persistence | Reconnecting clients on serverless scale-out can hit a different ephemeral instance | Wipes `st.session_state`, resetting Match Simulator scenarios and filters unexpectedly |
| Process-global state warning | `st.App.__doc__` notes process-global `config._main_script_path` pinning | Fragile under serverless lifecycle recycling |
| Local tooling & browser | `vercel` CLI not installed; Chrome DevTools remote debugging unavailable (`DevToolsActivePort` missing) | Cannot run automated Vercel login/import without user authorization |

## Recommended Production Hosting (Free, Zero Rewrite)

### Option 1 (Strongly Recommended): Streamlit Community Cloud
Native persistent Python server with zero 5-minute WebSocket cutoffs and full `st.session_state` isolation per user:
1. Open **https://share.streamlit.io** → **Continue with GitHub** (`maradanavamsi2007-cmd`).
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Configure:
   - Repository: `maradanavamsi2007-cmd/IPL-Match-Analytics-Dashboard`
   - Branch: `main`
   - Main file path: `app.py`
   - Advanced settings → Python version: `3.12`
4. Click **Deploy**.

### Option 2 (Optional Complementary): Vercel Landing Page
If a `.vercel.app` link is also desired for branding, host a lightweight static landing page on Vercel linking directly to the live Streamlit Community Cloud dashboard URL (not a replacement for the interactive analytics backend).

## Local Emergency Backup
```bash
python -m streamlit run app.py --server.port 8501
```
(Or double-click `run.bat` on Windows.)
