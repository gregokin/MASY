from pathlib import Path
import importlib.util,json,sys
import pytest
T=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('conditional_review_test',T/'conditional_review_and_run.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def report(**changes):
 d=dict(schema='masy.accepted_restart.independent_review.v1',verdict='accept',findings=[],reviewed_scope='exact submitted source-only candidate');d.update(changes)
 return dict(is_error=False,result=json.dumps(d))

def test_only_explicit_clean_review_of_exact_candidate_accepts():
 assert mod.validate_review(report())['verdict']=='accept'
 for value in ({'is_error':True,'result':report()['result']},{'result':'not JSON'},report(verdict='changes_required'),report(findings=[{'severity':'low','detail':'change needed'}]),report(reviewed_scope='another version')):
  with pytest.raises((ValueError,TypeError,KeyError)):mod.validate_review(value)


def test_documentation_commit_preserves_unrelated_staged_work(tmp_path):
 import subprocess
 repo=tmp_path/'test_repo';repo.mkdir()
 def git(*args,**kw):return subprocess.check_output(['git',*args],cwd=repo,text=True,**kw).strip()
 git('init','-b','review_fixture');git('config','user.name','Restart Test');git('config','user.email','fixture@example.invalid')
 (repo/'owned.md').write_text('before\n');(repo/'unrelated.txt').write_text('base\n');git('add','.');git('commit','-m','test fixture only')
 parent=git('rev-parse','HEAD')
 (repo/'unrelated.txt').write_text('user staged work\n');git('add','unrelated.txt')
 staged=git('rev-parse',':unrelated.txt')
 (repo/'owned.md').write_text('accepted\n')
 commit=mod.commit_owned_docs(str(repo),'review_fixture',parent,[str(repo/'owned.md')])
 assert git('rev-parse','HEAD')==commit and git('rev-list','--parents','-n','1',commit).split()==[commit,parent]
 assert git('diff-tree','--no-commit-id','--name-only','-r',commit)=='owned.md'
 assert git('diff','--cached','--name-only')=='unrelated.txt' and git('rev-parse',':unrelated.txt')==staged
 assert (repo/'unrelated.txt').read_text()=='user staged work\n'
 with pytest.raises(ValueError,match='parent moved'):mod.commit_owned_docs(str(repo),'review_fixture',parent,[str(repo/'owned.md')])
