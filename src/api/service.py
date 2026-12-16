"""Single-process, read-only FD001 demonstration service."""
from collections import OrderedDict
from threading import RLock
from time import monotonic
from uuid import uuid4

from .errors import RequestError


class LazyRetriever:
    def __init__(self):
        self.instance = None

    def search(self, question, k=3):
        if self.instance is None:
            from src.copilot.retrieval import Retriever, load_chunks
            self.instance = Retriever(load_chunks())
        return self.instance.search(question, k=k)


class EngineService:
    def __init__(self, history=None, intelligence=None, retriever=None,
                 max_sessions=64, session_ttl=1800, clock=monotonic):
        if max_sessions < 1 or session_ttl <= 0:
            raise ValueError('Invalid session limits')
        self._history = None if history is None else history.copy(deep=True)
        self._intelligence = intelligence
        self._retriever = retriever if retriever is not None else LazyRetriever()
        self._fleet = None
        self._copilot = None
        self._sessions = OrderedDict()
        self._max_sessions = max_sessions
        self._ttl = session_ttl
        self._clock = clock
        # The underlying intelligence engine has no concurrency guarantee.
        self.lock = RLock()

    @property
    def history(self):
        if self._history is None:
            from src.preprocessing.data_loader import load_dataset
            self._history = load_dataset(subset='FD001', split='test')
        return self._history

    @property
    def intelligence(self):
        if self._intelligence is None:
            from src.intelligence.engine import HealthIntelligenceEngine
            self._intelligence = HealthIntelligenceEngine()
        return self._intelligence

    def model_info(self):
        with self.lock:
            return self.intelligence.get_model_info()

    def _check_engine(self, engine_id):
        if engine_id not in set(self.history.engine_id):
            raise RequestError(404, 'Engine not found in FD001 test histories')

    def engine(self, engine_id):
        with self.lock:
            self._check_engine(engine_id)
            return self.intelligence.assess_engine(self.history, engine_id)

    def engine_history(self, engine_id):
        from src.intelligence.serialization import records
        with self.lock:
            self._check_engine(engine_id)
            return records(self.intelligence.get_engine_history(self.history, engine_id))

    def sensor_history(self, engine_id):
        from .sensors import sensor_history
        with self.lock:
            self._check_engine(engine_id)
            return sensor_history(self.history, engine_id)

    def explain(self, engine_id):
        with self.lock:
            self._check_engine(engine_id)
            return self.intelligence.explain_engine(self.history, engine_id)

    def fleet(self, capacity=None):
        from src.fleet_prioritization.ranking import allocate
        with self.lock:
            if capacity is not None and not 0 <= capacity <= self.history.engine_id.nunique():
                raise RequestError(422, 'Capacity exceeds fleet size')
            if self._fleet is None:
                self._fleet = self.intelligence.assess_fleet(self.history)
            # Do not mutate the cached, capacity-independent ranking.
            frame = self._fleet.copy(deep=True)
            if capacity is not None:
                frame = allocate(frame, capacity)
            return self.intelligence.export_report(frame)

    def priorities(self, capacity):
        report = self.fleet(capacity)
        return {'capacity': capacity, 'engines': [e for e in report['engines'] if e['Selected_For_Review']],
                'summary': report['summary'], 'limitations': report['limitations']}

    def _expire(self):
        now = self._clock()
        for key, (last, _) in list(self._sessions.items()):
            if now - last >= self._ttl:
                del self._sessions[key]

    def chat(self, question, session_id=None):
        from src.copilot.assistant import Copilot
        from src.copilot.session import Session
        with self.lock:
            self._expire()
            key = str(session_id) if session_id is not None else str(uuid4())
            if session_id is not None and key not in self._sessions:
                raise RequestError(404, 'Unknown or expired session; start a new chat')
            if self._copilot is None:
                self._copilot = Copilot(self.history, self.intelligence, self._retriever)
            if session_id is None:
                session = Session(self._copilot, strict_knowledge=True)
            else:
                session = self._sessions[key][1]
            response = session.answer(question)
            self._sessions[key] = (self._clock(), session)
            self._sessions.move_to_end(key)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return {'session_id': key, 'response': response}

    def reset(self, session_id):
        with self.lock:
            self._expire()
            key = str(session_id)
            if key not in self._sessions:
                raise RequestError(404, 'Unknown or expired session')
            session = self._sessions[key][1]
            session.reset()
            self._sessions[key] = (self._clock(), session)
            self._sessions.move_to_end(key)
            return {'session_id': key, 'status': 'reset'}
