"""Reusable post and content analysis for social-media research projects.

Modules (import the one you need; nothing heavy is imported here):

- ``store``      SQLite corpus of pages, posts, labels and fits, shared schema.
- ``taxonomy``   load a project's taxonomy JSON and validate label records against it.
- ``collect``    YouTube channel discovery, post metadata collection and review media.
- ``labels``     numbered visual review grids for a labeller, and label ingest.
- ``resonance``  per-page, age-adjusted resonance scores.
- ``taste``      hierarchical ridge taste model with leave-one-page-out and time-split validation.
- ``recording``  screen-recording analysis: facts, contact sheets, transcript words, tap-timed sound cues.

Project policy stays with each project: taxonomy values, neighbour-page weights,
channel lists, planners and builders. See CONTENT.md at the repository root.
"""
