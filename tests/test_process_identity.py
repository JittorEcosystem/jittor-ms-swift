"""Deterministic PID reuse schedules; no real signals or PID exhaustion."""
import io
from types import SimpleNamespace

import pytest

import posix_worker as supervisor
import worker_process as launcher


class ProcSchedule:
    def __init__(self, monkeypatch):
        self.rows = {100:self.row(100,99,1),200:self.row(200,100,10)}
        self.generations = {100:1,200:1}
        self.exited = set()
        self.descriptors = {}
        self.closed = set()
        self.sent = []
        self.reads = []
        self.opened = []
        self.poll_counts = {}
        self.on_poll = lambda pid,count:None
        self.children = lambda pid:{200} if pid == 100 else set()
        rig = self

        class Poll:
            def register(self,descriptor,event):
                self.descriptor=descriptor

            def poll(self,timeout):
                pid,generation=rig.descriptors[self.descriptor]
                rig.poll_counts[pid]=rig.poll_counts.get(pid,0)+1
                rig.on_poll(pid,rig.poll_counts[pid])
                dead=(self.descriptor in rig.closed or pid in rig.exited
                      or rig.generations.get(pid) != generation)
                return [(self.descriptor,1)] if dead else []

        monkeypatch.setattr(supervisor,'os',SimpleNamespace(close=self.closed.add))
        monkeypatch.setattr(supervisor,'select',SimpleNamespace(poll=Poll,POLLIN=1))
        monkeypatch.setattr(supervisor,'process_row',lambda pid:dict(self.rows[pid]) if pid in self.rows else None)
        monkeypatch.setattr(supervisor,'pidfd_open',self.open_descriptor)
        monkeypatch.setattr(supervisor,'pidfd_send_signal',self.send)
        monkeypatch.setattr(supervisor,'_child_pids',self.read_children)

    @staticmethod
    def row(pid,ppid,ticks):
        return dict(pid=pid,ppid=ppid,start_ticks=ticks,state='R',pgid=100,sid=100)

    def open_descriptor(self,pid):
        descriptor=1000+len(self.descriptors)
        self.descriptors[descriptor]=(pid,self.generations[pid])
        self.opened.append(pid)
        return descriptor

    def read_children(self,pid):
        self.reads.append(pid)
        return self.children(pid)

    def send(self,descriptor,sig):
        self.sent.append((self.descriptors[descriptor],sig))

    def replace_parent(self,same_ticks=False):
        self.generations[200]=2
        self.rows[200]=self.row(200,999,10 if same_ticks else 20)
        self.rows[300]=self.row(300,200,30)
        self.generations[300]=1


@pytest.mark.parametrize('stage',['before_parent_read','during_parent_read'])
@pytest.mark.parametrize('same_ticks',[False,True])
def test_reused_parent_cannot_lend_ownership_to_unrelated_child(monkeypatch,stage,same_ticks):
    rig=ProcSchedule(monkeypatch)
    changed=[]

    def replace():
        if not changed:
            changed.append(True)
            rig.replace_parent(same_ticks)

    def children(pid):
        if pid == 100:
            return set() if changed else {200}
        if pid == 200:
            if stage == 'during_parent_read':
                replace()
            return {300} if changed else set()
        return set()

    rig.children=children
    if stage == 'before_parent_read':
        rig.on_poll=lambda pid,count:replace() if pid == 200 and count == 3 else None
    rows=supervisor.descendants(100)
    for row in rows:
        supervisor.signal_owned(row,15)
    assert changed
    assert not rows
    assert not rig.sent
    assert rig.closed == set(rig.descriptors)
    if stage == 'before_parent_read':
        assert 200 not in rig.reads
    else:
        assert 200 in rig.reads and 300 in rig.opened


def test_signal_uses_original_leaf_pidfd_after_same_tick_pid_reuse(monkeypatch):
    rig=ProcSchedule(monkeypatch)
    leaf=supervisor.bind_process(200)
    rig.replace_parent(same_ticks=True)
    supervisor.signal_owned(leaf,15)
    assert rig.opened == [200]
    assert not rig.sent
    leaf.close()
    assert rig.closed == set(rig.descriptors)


def test_plain_pid_snapshot_is_not_signal_authority(monkeypatch):
    rig=ProcSchedule(monkeypatch)
    with pytest.raises(TypeError,match='originally owned pidfd'):
        supervisor.signal_owned(dict(rig.rows[200]),15)
    assert not rig.opened and not rig.sent


def test_bad_receipt_after_reaping_cannot_reacquire_reused_scope_root(monkeypatch,tmp_path):
    rig=ProcSchedule(monkeypatch)
    rig.children=lambda pid:{300} if rig.generations[100] == 2 else set()

    class Process:
        pid=100
        returncode=None

        def wait(self,timeout):
            self.returncode=0
            rig.generations[100]=2
            rig.exited.discard(100)
            rig.rows[100]=rig.row(100,999,1)  # Same tick, different kernel process.
            rig.rows[300]=rig.row(300,100,30)
            rig.generations[300]=1
            return 0

    def start(self,command,env,cwd):
        self.supervised=True
        self.process=Process()
        self.identity=dict(rig.rows[100])
        self.root_identity=supervisor.bind_process(100)
        self.status_file=io.BytesIO(b'not a JSON receipt')
        self.worker_returncode=0
        return self.process

    def wait(self,timeout):
        rig.exited.add(100)  # Exited but deliberately not reaped yet.
        return 0

    monkeypatch.setattr(launcher,'os',SimpleNamespace(name='posix'))
    monkeypatch.setattr(launcher._PosixScope,'start',start)
    monkeypatch.setattr(launcher._PosixScope,'wait',wait)
    record=launcher.run_worker(['host-fixture'],env={},cwd=tmp_path,timeout=1)
    assert record['returncode'] != 0
    assert record['process_control']['supervisor_process_exit_code'] == 0
    assert record['process_control']['cleanup_errors']
    assert rig.generations[100] == 2
    assert rig.opened == [100]
    assert not rig.reads and not rig.sent
    assert rig.closed == set(rig.descriptors)
