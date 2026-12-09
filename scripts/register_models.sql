-- ============================================================================
-- SpectraGuard Model Version Registration SQL
-- ============================================================================
--
-- Generated for Supabase PostgreSQL
-- Date: 2026-12-05T23:31:03.471880
--
-- Usage:
-- 1. Run as deepfake_owner role:
--    psql -h <HOST> -U deepfake_owner -d <DB> -f register_models.sql
--
-- 2. Or paste into Supabase SQL Editor while logged in as owner role
--
-- 3. Or run via Python:
--    python scripts/register_models_sql.py --execute --connection-string <URL>
--
-- The ON CONFLICT DO NOTHING clause makes this idempotent; running multiple
-- times will not create duplicates.
--
-- ============================================================================

BEGIN;


-- Model A1: face_manipulation / rgb
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    '28150fb7d77cfdc2481487e94648634650017ce82a78a2c5789fc1e258b22b36',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\deepfake-2026\rgb\deepfake_2026-rgb-resnet18-best.pt',
    'deepfake_2026-rgb-resnet18-best.pt',
    'face_manipulation',
    'ResNet-18',
    224,
    1080,
    '{"real": 0, "fake": 1}',
    'deepfake_2026',
    '1',
    6,
    0.9963735267452403,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;


-- Model A2: face_manipulation / fft
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    'b10e177d64f1a74f03184ff969b8c64152a3f8e8b8f84f71fcdcac50c25988aa',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\deepfake-2026\fft\deepfake_2026-fft-resnet18-best.pt',
    'deepfake_2026-fft-resnet18-best.pt',
    'face_manipulation',
    'ResNet-18',
    224,
    1080x1080,
    '{"real": 0, "fake": 1}',
    'deepfake_2026',
    '1',
    4,
    0.9891205802357208,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;


-- Model A3: face_manipulation / fusion
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    '862b8226eed040d02c6237dfe3146d4d248a4128156cebeac9826ddeee913070',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\deepfake-2026\fusion\deepfake_2026-fusion-resnet18-best.pt',
    'deepfake_2026-fusion-resnet18-best.pt',
    'face_manipulation',
    'Two-branch ResNet-18',
    224,
    1080x1080,
    '{"real": 0, "fake": 1}',
    'deepfake_2026',
    '1',
    1,
    0.9927470534904805,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;


-- Model B1: ai_generated_vs_real / rgb
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    '5d0f76da869993ca295c23dd66d6cf8ce14bbf40ea49dafdd848dd0813405fac',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\ai-generated-kaggle\rgb-full\ai_vs_human-rgb-resnet18-best.pt',
    'ai_vs_human-rgb-resnet18-best.pt',
    'ai_generated_vs_real',
    'ResNet-18',
    224,
    512,
    '{"real": 0, "ai_generated": 1}',
    'ai_vs_human',
    '1',
    5,
    0.992,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;


-- Model B2: ai_generated_vs_real / fft
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    '4c9fe0fc49d38a70805f45c27753983184c5f415fc483fced5f17ee661a64cca',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\ai-generated-kaggle\fft-full\ai_vs_human-fft-resnet18-best.pt',
    'ai_vs_human-fft-resnet18-best.pt',
    'ai_generated_vs_real',
    'ResNet-18',
    224,
    768x512,
    '{"real": 0, "ai_generated": 1}',
    'ai_vs_human',
    '1',
    5,
    0.841,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;


-- Model B3: ai_generated_vs_real / fusion
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    gen_random_uuid(),
    NOW(),
    NOW(),
    'e6708b153ee4312297209d97123817874a172a1a5bc98ae1e4b443057d13dbfd',
    'E:\Projects\Deepfake detector\experiments\kaggle-2026\ai-generated-kaggle\fusion-full\ai_vs_human-fusion-resnet18-best.pt',
    'ai_vs_human-fusion-resnet18-best.pt',
    'ai_generated_vs_real',
    'Two-branch ResNet-18',
    224,
    768x512,
    '{"real": 0, "ai_generated": 1}',
    'ai_vs_human',
    '1',
    3,
    0.982,
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;

-- Summary
SELECT
    task,
    COUNT(*) as models,
    MAX(created_at) as latest_registration,
    STRING_AGG(checkpoint_filename, ', ') as checkpoints
FROM model_versions
WHERE dataset IN ('deepfake_2026', 'ai_vs_human')
GROUP BY task
ORDER BY task;

COMMIT;
