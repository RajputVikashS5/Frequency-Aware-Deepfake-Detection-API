import { appConfig } from '../config/appConfig';
import { apiClient } from './api';
import { analyzeInDemoMode } from './demoService';
import { historyService } from './historyService';
import { authService } from './authService';

const activeResults = new Map();

/**
 * Main analysis facade. Dispatches to Demo Service or Backend API based on appConfig.
 */
export const analysisService = {
  /**
   * Performs image forensic analysis.
   * @param {File} file 
   * @param {string} previewUrl 
   * @returns {Promise<object>}
   */
  async analyzeImage(file, previewUrl) {
    let result;

    if (appConfig.isDemoMode) {
      result = await analyzeInDemoMode(file, previewUrl);
    } else {
      if (!authService.getToken()) {
        throw new Error('Sign in with a valid account token before uploading an image.');
      }

      const formData = new FormData();
      formData.append('file', file);

      try {
        // Let axios set the multipart/form-data Content-Type and boundary
        // automatically; an explicit header without a boundary breaks uploads.
        const response = await apiClient.post('/api/v1/analyze', formData);

        const raw = response.data;
        const inferenceAvailable = raw.inference_available === true;
        const isManipulated = raw.prediction === 'likely_manipulated';
        const isInconclusive = raw.prediction === 'inconclusive';
        const isManipulationModel = ['faceforensicspp', 'forgerynet'].includes(raw.checkpoint_task);
        result = {
          id: raw.id || null,
          timestamp: new Date().toISOString(),
          processingTimeMs: null,
          isDemo: false,
          persisted: raw.persisted === true,
          isDiagnostic: !inferenceAvailable,
          disclaimer: inferenceAvailable
            ? isManipulationModel
              ? 'FACEFORENSICS++ RGB MODEL — MANIPULATED VS REAL'
              : 'AI-GENERATED VS REAL MODEL — UNCALIBRATED OUTPUT'
            : 'DIAGNOSTIC OUTPUT — NOT A VALIDATED MODEL PREDICTION',
          verdict: inferenceAvailable
            ? (isInconclusive ? 'Inconclusive' : (isManipulated ? 'Likely Manipulated' : 'Likely Real'))
            : 'Diagnostic inspection complete',
          isManipulated: inferenceAvailable && !isInconclusive ? isManipulated : null,
          isInconclusive,
          confidencePct: inferenceAvailable && typeof raw.score === 'number' ? raw.score * 100 : null,
          realProbabilityPct:
            inferenceAvailable && typeof raw.real_probability === 'number'
              ? raw.real_probability * 100
              : null,
          fakeProbabilityPct:
            inferenceAvailable && typeof raw.fake_probability === 'number'
              ? raw.fake_probability * 100
              : null,
          scoreType: raw.score_type || 'No classifier score available',
          scores: null,
          metadata: {
            filename: file.name,
            fileSize: file.size,
            mimeType: file.type,
            sha256Digest: raw.metadata?.sha256 || 'N/A',
          },
          visualizations: {
            originalPreviewUrl: previewUrl,
            faceCropUrl: raw.visualizations?.face_crop,
            fftSpectrumUrl: raw.visualizations?.fft_spectrum,
            dwtSubbandsUrl: raw.visualizations?.dwt_subbands,
            spatialHeatmapUrl: raw.visualizations?.spatial_heatmap,
          },
          spectralProfile: raw.spectral_profile || [],
          findings: raw.findings || [],
          modelVersion: raw.model_version,
          checkpointTask: raw.checkpoint_task,
          labelSemantics: raw.label_semantics,
          domainWarning: raw.domain_warning,
          status: raw.status,
          inferenceAvailable,
          diagnosticMessage: raw.message,
          verdictState: raw.verdict_state || (inferenceAvailable ? 'INCONCLUSIVE' : 'DIAGNOSTIC ONLY'),
          modelAgreement: raw.model_agreement || null,
          models: Array.isArray(raw.models) ? raw.models : [],
          modelAvailability: Array.isArray(raw.model_availability) ? raw.model_availability : [],
          detections: Array.isArray(raw.detections) ? raw.detections : [],
          extended: raw.extended || null,
          dwtLevels: raw.dwt_levels || {},
          separateDetections: raw.separate_detections || {},
        };
      } catch (err) {
        console.error('API call failed, unable to complete analysis:', err);
        throw err;
      }
    }

    if (result.persisted && !result.id) {
      throw new Error('The server marked this analysis persisted but returned no record ID.');
    }
    if (!result.id) {
      result.id = `active-${Date.now().toString(36)}-${Math.random().toString(36).substring(2, 6)}`;
    }
    activeResults.set(result.id, result);
    return result;
  },

  /**
   * Retrieves a current-session result or an authenticated server record.
   * @param {string} id 
   * @returns {Promise<object | null>}
   */
  async getAnalysisById(id) {
    if (id && id.startsWith('active-')) {
      // Ephemeral, never-persisted session: only the in-memory result exists.
      if (activeResults.has(id)) {
        return activeResults.get(id);
      }
      throw new Error('This analysis session has expired or was cleared from memory. Please upload and analyze the image again.');
    }
    if (appConfig.isDemoMode) {
      return activeResults.has(id) ? activeResults.get(id) : null;
    }
    // For a persisted analysis the server record is authoritative (it carries
    // retained artifacts). Fetch it, but keep the live in-memory blob preview
    // if we still have one so the just-uploaded image displays immediately.
    const server = await historyService.getAnalysisById(id);
    const cached = activeResults.get(id);
    if (cached?.visualizations?.originalPreviewUrl) {
      server.visualizations = {
        ...server.visualizations,
        originalPreviewUrl: cached.visualizations.originalPreviewUrl,
      };
    }
    return server;
  },

  getArtifactUrl(analysisId, artifactId) {
    return historyService.getArtifactUrl(analysisId, artifactId);
  },

  async deleteAnalysis(id) {
    await historyService.deleteAnalysis(id);
    activeResults.delete(id);
  },
};
