# ImageForensics AI — Frontend Application

Academic research frontend for **Frequency-Aware Deepfake Detection and Image Forensics Using Spatial-Frequency Fusion**.

This client application provides a dark-navy forensic dashboard that visualizes spatial RGB features alongside 2D Fourier (FFT) log-magnitude spectra, Haar discrete wavelet (DWT) subband energy, and radial power-law falloff profiles.

---

## Key Features

- **Multi-Branch Forensic Visualizations**: Centered 2D Fast Fourier Transform (FFT) magnitude spectrum, Haar discrete wavelet (DWT) decomposition (LL, HL, LH, HH), and Error Level Analysis (ELA) heatmaps.
- **Client-Side File Validation Pipeline**: Enforces 10 MB maximum upload size, strict MIME-type & extension validation (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`), and image decode validation with safe Object URL revocation.
- **Dual Operating Modes**:
  - **Demo Mode (`VITE_DEMO_MODE=true`)**: Generates client-side forensic decompositions and illustrative prototype metrics, clearly labeled with disclaimers.
  - **Live API Mode (`VITE_DEMO_MODE=false`)**: Uses the FastAPI analysis and authenticated history endpoints. Results are marked as saved only after the backend confirms persistence.
- **Account History**: Lists, opens, and deletes owner-scoped server records. Retained originals are fetched through short-lived, owner-checked presigned URLs.
- **Legacy History Notice**: Existing `localStorage` records are read-only and are not imported, changed, or deleted by the server-history flow.
- **Accessible Dark Design System**: Charcoal/slate palette with cyan, blue, and violet forensic accents conforming to WCAG contrast standards, keyboard focus rings, and screen-reader accessibility labels.
- **Authentication**: Demo mode has local prototype sign-in. Live mode supports Google sign-in: the backend verifies the Google ID token and returns a short-lived API JWT.

---

## Quickstart

### 1. Prerequisites
- Node.js >= 18
- npm >= 9

### 2. Installation
```bash
cd frontend
npm install
```

### 3. Local Development Server
```bash
npm run dev
```
The application will be available at `http://localhost:5173`.

### 4. Running the Test Suite
Run the unit, component, and upload-to-delete history-flow tests using Vitest and React Testing Library:
```bash
npm test
```
To run tests in interactive watch mode:
```bash
npm run test:watch
```

### 5. Production Build
```bash
npm run build
npm run preview
```

---

## Backend Integration (FastAPI)

When connecting the frontend to the backend:

### 1. Configure Environment Variables
Create `frontend/.env`:
```env
VITE_DEMO_MODE=false
VITE_ENABLE_AUTH=true
VITE_APP_NAME="ImageForensics AI"
VITE_GOOGLE_CLIENT_ID=YOUR_GOOGLE_OAUTH_WEB_CLIENT_ID
```

The Vite development server proxies API requests to `http://127.0.0.1:8000`.
Leave `VITE_API_BASE_URL` unset to use the current origin; production serves
the frontend and API from the same Render service.

Create a Google OAuth 2.0 Web client in Google Cloud Console and add your frontend origin (for local development, `http://localhost:5173`) to its authorized JavaScript origins. Set the same client ID as `VITE_GOOGLE_CLIENT_ID` in the frontend and `GOOGLE_OAUTH_CLIENT_ID` in the backend. Configure the backend's `AUTH_JWT_SECRET` (at least 32 characters), `AUTH_JWT_ISSUER`, and `AUTH_JWT_AUDIENCE`; the signing secret must remain backend-only. Google sign-in on either page creates or signs into the same Google identity and stores only the API JWT in `sessionStorage`.

### 2. Start the Backend API Server
From the repository root:
```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The history UI uses `GET /api/v1/analyses`, `GET /api/v1/analyses/{id}`, the owner-checked artifact presigned-URL endpoint, and `DELETE /api/v1/analyses/{id}`. Enable backend persistence for saved history. Retained-image retrieval is available only when upload retention is enabled; otherwise the analysis remains in history without an original-image artifact.

Existing browser-local history is shown as a read-only notice and is never silently uploaded or deleted.

### 3. Diagnostic-Only Scope
> **IMPORTANT NOTE**: The current backend endpoint `/api/v1/analyze` operates in **Diagnostic Mode**. It isolates facial regions and produces multi-branch spatial and frequency decompositions. **No deepfake classification verdict or confidence score is produced by the model in this phase.** The frontend displays a **Diagnostic Only** badge and disables classifier verdict cards accordingly.

---

## Directory Structure

```text
frontend/
├── dist/                      # Production build output
├── public/                    # Static assets
├── src/
│   ├── app/
│   │   ├── router.jsx         # Centralized React Router configuration
│   ├── components/
│   │   ├── common/            # ConfidenceBar, ConfirmDialog, EmptyState, ScoreCard, PredictionBadge
│   │   ├── history/           # HistoryTable, HistoryFilters
│   │   ├── layout/            # Navbar, Footer, PageLayout, DemoBanner
│   │   ├── results/           # FrequencySpectrumViewer, WaveletViewer, SpectralChart, AnalysisSummary
│   │   └── upload/            # ImageDropzone, ImagePreview, FileMetadata, ValidationMessage
│   ├── config/
│   │   └── appConfig.js       # Central configuration, feature flags, limits, disclaimers
│   ├── pages/
│   │   ├── HomePage.jsx       # Hero, multi-branch overview, pipeline diagram
│   │   ├── AnalyzePage.jsx    # Image intake, dropzone, validation, in-memory processing
│   │   ├── ResultsPage.jsx    # Forensic canvas, diagnostic banner, spectrum viewer
│   │   ├── HistoryPage.jsx    # Authenticated server history, search, filters, delete
│   │   ├── Methodology.jsx    # Scientific theory, mathematical foundations, pipeline flowchart
│   │   ├── LoginPage.jsx      # Demo login or live verified bearer-token sign-in
│   │   └── RegisterPage.jsx   # Demo registration; live accounts use the identity provider
│   ├── services/
│   │   ├── analysisService.js # Facade dispatching to demoService or FastAPI apiClient
│   │   ├── api.js             # Axios client with base URL, timeout, and bearer auth
│   │   ├── authService.js     # Demo auth and verified live-token session handling
│   │   ├── demoService.js     # Client-side 2D canvas FFT & DWT decomposition
│   │   ├── historyService.js  # Authenticated server history and read-only legacy lookup
│   │   └── reportService.js   # Printable forensic PDF and text summary generator
│   ├── test/
│   │   └── setup.js           # Vitest setup with jest-dom matchers and canvas polyfill
│   ├── utils/
│   │   ├── fileValidation.js  # Size, MIME, extension, and decode validators
│   │   └── formatters.js      # Date and byte formatters
│   ├── App.jsx                # Main application component mounting AppRoutes
│   ├── index.css              # Tailwind utilities, root dark theme, custom scrollbar
│   └── main.jsx               # Application entrypoint
├── FRONTEND_DOCUMENTATION.md  # Comprehensive architecture & design system specification
├── package.json               # Scripts, dependencies, and vitest config
├── tailwind.config.js         # Semantic design tokens (canvas, card, border, accents)
└── vite.config.js             # Vite configuration with jsdom test environment
```
