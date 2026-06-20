# streamlit_search.py
#!/usr/bin/env python
"""
Application Streamlit simplifiée pour la recherche juridique.
"""

import streamlit as st
import time
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from config import Config, create_embedder

# Configuration de la page
st.set_page_config(
    page_title="Recherche Juridique",
    page_icon="⚖️",
    layout="wide"
)

# Initialisation
if 'embedder' not in st.session_state:
    st.session_state.embedder = None
if 'client' not in st.session_state:
    st.session_state.client = None

class LegalSearch:
    """Recherche juridique simplifiée."""
    
    def __init__(self):
        self.collection_name = "code_penal"
        self._connect()
    
    def _connect(self):
        """Se connecter aux services."""
        try:
            if st.session_state.embedder is None:
                st.session_state.embedder = create_embedder("qwen")
            
            if st.session_state.client is None:
                st.session_state.client = QdrantClient(
                    host=Config.QDRANT_HOST,
                    port=Config.QDRANT_PORT
                )
            
            self.embedder = st.session_state.embedder
            self.client = st.session_state.client
            return True
        except Exception as e:
            st.error(f"❌ Erreur de connexion: {e}")
            return False
    
    def search(self, query: str, limit: int = 5):
        """Rechercher des documents similaires."""
        if not query or not query.strip():
            return []
        
        try:
            # Embedder la requête
            query_vector = self.embedder.embed_text(query)
            if query_vector is None:
                return []
            
            # Filtrer les articles abrogés
            filter_obj = Filter(
                must=[
                    FieldCondition(
                        key="is_abrogated",
                        match=MatchValue(value=False)
                    )
                ]
            )
            
            # Rechercher
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                query_filter=filter_obj,
            )
            
            # Formater les résultats
            formatted = []
            for point in results.points:
                payload = point.payload
                formatted.append({
                    "score": point.score,
                    "article_label": payload.get("article_label", "N/A"),
                    "livre": payload.get("livre", ""),
                    "titre": payload.get("titre", ""),
                    "chapitre": payload.get("chapitre", ""),
                    "section": payload.get("section", ""),
                    "raw_text": payload.get("raw_text", ""),
                    "source": payload.get("source", ""),
                    "is_abrogated": payload.get("is_abrogated", False),
                })
            
            return formatted
            
        except Exception as e:
            st.error(f"❌ Erreur de recherche: {e}")
            return []

# Titre
st.title("⚖️ Recherche Juridique")
st.markdown("---")

# Initialiser la recherche
search = LegalSearch()

if not search._connect():
    st.stop()

# Zone de recherche
query = st.text_input(
    "🔍 Entrez votre recherche:",
    placeholder="Ex: peine pour terrorisme, violence, abus de confiance...",
    key="search_input"
)

col1, col2 = st.columns([1, 5])
with col1:
    limit = st.selectbox("Résultats", [3, 5, 10, 20], index=1)
with col2:
    search_button = st.button("🔍 Rechercher", type="primary", use_container_width=True)

# Effectuer la recherche
if search_button and query:
    with st.spinner(f"Recherche de '{query}'..."):
        results = search.search(query, limit)
        
        if results:
            st.success(f"✅ {len(results)} résultats trouvés")
            st.markdown("---")
            
            for i, result in enumerate(results, 1):
                # Score et titre
                st.markdown(f"### {i}. {result['article_label']}")
                st.markdown(f"**Score de pertinence:** `{result['score']:.4f}`")
                
                # Hiérarchie
                hierarchy = []
                for key in ['livre', 'titre', 'chapitre', 'section']:
                    if result.get(key):
                        hierarchy.append(result[key])
                if hierarchy:
                    st.markdown(f"**📂 Hiérarchie:** {' > '.join(hierarchy)}")
                
                # Statut
                if result['is_abrogated']:
                    st.markdown("**Statut:** ❌ Abrogé")
                else:
                    st.markdown("**Statut:** ✅ Actif")
                
                # Source
                if result['source']:
                    st.markdown(f"**📄 Source:** {result['source']}")
                
                # Texte complet
                st.markdown("**📝 Texte:**")
                st.markdown(f"```\n{result['raw_text']}\n```")
                
                st.markdown("---")
        else:
            st.warning(f"❌ Aucun résultat trouvé pour '{query}'")

elif search_button and not query:
    st.warning("⚠️ Veuillez entrer une requête")

# Pied de page
st.caption(f"🔍 Connecté à: {Config.OLLAMA_HOST}:{Config.OLLAMA_PORT}")
st.caption("⚖️ Recherche sémantique sur les codes juridiques marocains")