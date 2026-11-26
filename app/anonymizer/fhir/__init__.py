"""FHIR Bundle support for the FHIR job (jobs/fhir_bundle.py).

  paths.py     SKALD-style path patterns and the walk over a bundle's string leaves
  rawjson.py   rewrite single string values of a JSON file, every other byte kept
  xhtml.py     narrative divs: detect over text nodes, rewrite them, keep the markup valid
  context.py   the bundle's own names / identifiers / phones, found again in its free text
"""
