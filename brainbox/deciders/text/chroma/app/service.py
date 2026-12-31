from pathlib import Path
import chromadb
import joblib
try:
    from interface import IChroma
    from intent_classifier import IntentClassifier
    from model import MODEL_NAME
except ImportError:
    from brainbox.deciders.text.chroma.app.interface import IChroma
    from brainbox.deciders.text.chroma.app.intent_classifier import IntentClassifier
    from brainbox.deciders.text.chroma.app.model import MODEL_NAME


class ChromaService(IChroma):
    def __init__(self, chroma_path: str = '/chroma', model_cache: str = '/home/app/fastembed_cache'):
        from fastembed import TextEmbedding
        self._embed_model = TextEmbedding(MODEL_NAME, cache_dir=model_cache)
        self.client = chromadb.PersistentClient(path=chroma_path)
        self._loaded_collection_name: str|None = None
        self._loaded_collection = None
        self.classifiers_folder = Path(chroma_path)/'classifiers'
        self._classifiers: dict[str, IntentClassifier] = {}  # by collection, those that have been asked for

    def _get_collection_name(self, collection_name: str|None) -> str:
        if collection_name is None:
            return 'default'
        return collection_name

    def _get_collection(self, collection_name: str|None):
        collection_name = self._get_collection_name(collection_name)
        if self._loaded_collection is None or self._loaded_collection_name is None or self._loaded_collection_name !=collection_name:
            self._loaded_collection_name = collection_name
            self._loaded_collection = self.client.get_or_create_collection(
                collection_name,
                metadata={'hnsw:space': 'cosine'},
            )
        return self._loaded_collection

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._embed_model.embed(texts)]

    def _recreate_collection(self, collection_name: str|None):
        name = self._get_collection_name(collection_name)
        self._classifiers.pop(name, None)
        self._classifier_file(name).unlink(missing_ok=True)
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        collection = self.client.create_collection(
            name,
            metadata={'hnsw:space': 'cosine'},
        )
        # The cached handle points at the collection that has just been deleted, so retraining
        # the same collection would break every later query until the service is restarted.
        self._loaded_collection_name = name
        self._loaded_collection = collection
        return collection

    def _add(self, collection, texts: list[str], embeddings: list[list[float]], metadatas: list[dict]):
        chunk_size = 5000
        for start in range(0, len(texts), chunk_size):
            end = start + chunk_size
            collection.add(
                ids=[str(i) for i in range(start, min(end, len(texts)))],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )

    def train(self, utterances: list[dict], collection_name: str|None = None) -> None:
        collection = self._recreate_collection(collection_name)
        if not utterances:
            return
        texts = [u['text'] for u in utterances]
        embeddings = self._encode(texts)
        metadatas = [{'intent': u.get('intent', ''), 'language': u.get('language', '')} for u in utterances]
        self._add(collection, texts, embeddings, metadatas)
        self._train_classifier(collection_name, texts, embeddings, metadatas)

    def _read(self, collection) -> dict[str, list]:
        """Chroma fails if tens of thousands of utterances are asked at once"""
        result = {key: [] for key in ('ids', 'documents', 'metadatas', 'embeddings')}
        for start in range(0, collection.count(), 5000):
            chunk = collection.get(include=['documents', 'metadatas', 'embeddings'], limit=5000, offset=start)
            for key in result:
                result[key].extend(chunk[key])
        return result

    def export_collection(self, collection_name: str|None = None) -> list[dict]:
        result = self._read(self._get_collection(collection_name))
        records = [
            {
                'id': result['ids'][i],
                'text': result['documents'][i],
                'intent': result['metadatas'][i]['intent'],
                'language': result['metadatas'][i]['language'],
                'embedding': [float(x) for x in result['embeddings'][i]],
            }
            for i in range(len(result['ids']))
        ]
        records.sort(key=lambda r: int(r['id']))
        for r in records:
            del r['id']
        return records

    def import_collection(self, records: list[dict], collection_name: str|None = None) -> None:
        collection = self._recreate_collection(collection_name)
        if not records:
            return
        texts = [r['text'] for r in records]
        embeddings = [r['embedding'] for r in records]
        metadatas = [{'intent': r['intent'], 'language': r['language']} for r in records]
        self._add(collection, texts, embeddings, metadatas)
        self._train_classifier(collection_name, texts, embeddings, metadatas)

    def find_neighbors(self, text: str, k: int = 5, collection_name: str|None = None) -> list[dict]:
        embedding = self._encode([text])
        collection = self._get_collection(collection_name)
        results = collection.query(query_embeddings=embedding, n_results=k)
        return [
            {
                'text': results['documents'][0][i],
                'intent': results['metadatas'][0][i]['intent'],
                'distance': results['distances'][0][i],
            }
            for i in range(len(results['documents'][0]))
        ]

    def classify(self, texts: list[str], collection_name: str|None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        classifier = self._get_classifier(collection_name)
        return classifier.scores(texts, self._encode(texts), by_nearest) if len(texts) > 0 else []

    def familiarity(self, texts: list[str], collection_name: str|None = None) -> list[float]:
        classifier = self._get_classifier(collection_name)
        return [classifier.familiarity(text) for text in texts]

    def _classifier_file(self, collection_name: str) -> Path:
        return self.classifiers_folder/f'{collection_name}.{IntentClassifier.VERSION}.joblib'

    def _train_classifier(self, collection_name: str|None, texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        name = self._get_collection_name(collection_name)
        self._classifiers[name] = IntentClassifier(texts, embeddings, [metadata['intent'] for metadata in metadatas])
        self.classifiers_folder.mkdir(exist_ok=True)
        joblib.dump(self._classifiers[name], self._classifier_file(name))

    def _get_classifier(self, collection_name: str|None) -> IntentClassifier:
        name = self._get_collection_name(collection_name)
        if name not in self._classifiers:
            try:
                self._classifiers[name] = joblib.load(self._classifier_file(name))
            except Exception:  # there is no file of this version, or it was not written to the end
                records = self.export_collection(collection_name)
                if len(records) == 0:
                    raise ValueError(f'The collection `{name}` is empty, train or import it')
                self._train_classifier(name, [r['text'] for r in records], [r['embedding'] for r in records], records)
        return self._classifiers[name]

    def get_vector(self, text: str) -> list[float]:
        return self._encode([text])[0]
