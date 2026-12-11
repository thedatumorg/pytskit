# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------
import os
import re
import sys

ROOT = os.path.abspath('..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.abspath('_ext'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'pytskit'
copyright = '2025-2026, pytskit Contributors'
author = 'pytskit Contributors'
with open(os.path.join(ROOT, 'pyproject.toml'), encoding='utf-8') as f:
    release = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M).group(1)
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',           # Auto-generate from docstrings
    'sphinx.ext.napoleon',          # NumPy/Google docstrings
    'sphinx.ext.viewcode',          # Source code links
    'sphinx.ext.intersphinx',       # Link to other docs
    'sphinx.ext.autosummary',       # Generate summary tables
    'sphinx.ext.coverage',          # Check coverage
    'sphinx_autodoc_typehints',     # <--- ADDED: Better type hint support
    'sphinx_design',                # Tabs and grids on the landing page
    'sphinx_copybutton',            # Copy button on code blocks
    'pytskit_docs',                 # Local helpers, see _ext/
]

# Strip shell / REPL prompts when copying code
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

language = 'en'

# -- Autodoc configuration ---------------------------------------------------
# Show everything by default
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    # 'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__',
    'show-inheritance': True,
    'inherited-members': False,
    'imported-members': False,
}

# -- Autosummary configuration -----------------------------------------------
# Enable recursive generation
autosummary_generate = True
autosummary_imported_members = False

# Suppress expected warnings
suppress_warnings = [
    'autosummary.import_cycle',
    'autosummary.stub',
    'ref.footnote',
    'ref.ref',
]

autosummary_generate_overwrite = True

# -- Napoleon configuration --------------------------------------------------
# Support for NumPy and Google style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_title = 'pytskit'
html_static_path = ['_static']
html_favicon = '_static/favicon.png'

# Add custom CSS and JavaScript
html_css_files = [
    'custom.css',
]


# All navigation is in the bar at the top: no sidebars on any page.
html_sidebars = {'**': []}
html_show_sourcelink = False

html_theme_options = {
    'logo': {
        'text': 'pytskit',
        'image_light': '_static/pytskit-mark.png',
        'image_dark': '_static/pytskit-mark.png',
    },
    'navbar_align': 'left',
    'navbar_persistent': ['search-button-field'],
    'header_links_before_dropdown': 6,
    'github_url': 'https://github.com/thedatumorg/pytskit',
    'icon_links': [
        {
            'name': 'PyPI',
            'url': 'https://pypi.org/project/pytskit/',
            'icon': 'fa-brands fa-python',
        },
    ],
    'secondary_sidebar_items': [],
    'footer_start': ['copyright'],
    'footer_end': [],
}

# -- Options for intersphinx extension ---------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html#configuration

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'sklearn': ('https://scikit-learn.org/stable/', None),
    'torch': ('https://pytorch.org/docs/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
}

# --- DEFINE DUMMY 'CITE' ROLE ---
from docutils import nodes

def cite_role(name, rawtext, text, lineno, inliner, options={}, content=[]):
    """
    Turn :cite:`something` into just standard text "something"
    to prevent warnings without needing a full bibliography setup.
    """
    return [nodes.Text(text)], []

def setup(app):
    # Register the 'cite' role
    app.add_role('cite', cite_role)

