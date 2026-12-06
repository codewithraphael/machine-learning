# Container notes

The root Dockerfile is a learning image. It trains a sample model during image build so the
demo can start without a prebuilt artifact. Production should use a multi-stage, non-root,
minimal image and copy in an immutable model artifact produced by CI/training. Do not use
the example database password outside local development.
