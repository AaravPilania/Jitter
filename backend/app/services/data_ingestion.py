"""Data ingestion from JUnit XML and GitHub Actions API."""
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional
from datetime import datetime
from pathlib import Path
import requests
from github import Github
from app.models.schemas import TestResult
from app.core.config import settings


class JUnitParser:
    """Parse JUnit XML test results."""
    
    @staticmethod
    def parse_file(xml_path: str) -> List[TestResult]:
        """Parse a JUnit XML file and extract test results."""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        results = []
        
        # Handle both <testsuite> and <testsuites> root elements
        testsuites = root.findall('.//testsuite')
        if not testsuites:
            testsuites = [root] if root.tag == 'testsuite' else []
        
        for testsuite in testsuites:
            for testcase in testsuite.findall('testcase'):
                test_name = testcase.get('name', '')
                class_name = testcase.get('classname', '')
                duration = float(testcase.get('time', 0))
                
                # Determine status
                failure = testcase.find('failure')
                error = testcase.find('error')
                skipped = testcase.find('skipped')
                
                if failure is not None:
                    status = 'failed'
                    failure_message = failure.get('message', '') or failure.text
                elif error is not None:
                    status = 'error'
                    failure_message = error.get('message', '') or error.text
                elif skipped is not None:
                    status = 'skipped'
                    failure_message = None
                else:
                    status = 'passed'
                    failure_message = None
                
                # Extract metadata from properties if available
                properties = {}
                props_elem = testcase.find('properties')
                if props_elem is not None:
                    for prop in props_elem.findall('property'):
                        properties[prop.get('name', '')] = prop.get('value', '')
                
                result = TestResult(
                    test_name=test_name,
                    class_name=class_name if class_name else None,
                    status=status,
                    duration=duration,
                    failure_message=failure_message,
                    commit_sha=properties.get('commit_sha', 'unknown'),
                    build_id=properties.get('build_id', 'unknown'),
                    timestamp=datetime.fromisoformat(properties.get('timestamp', datetime.now().isoformat()))
                )
                
                results.append(result)
        
        return results
    
    @staticmethod
    def parse_string(xml_content: str, commit_sha: str, build_id: str, timestamp: datetime) -> List[TestResult]:
        """Parse JUnit XML from string."""
        root = ET.fromstring(xml_content)
        
        results = []
        
        testsuites = root.findall('.//testsuite')
        if not testsuites:
            testsuites = [root] if root.tag == 'testsuite' else []
        
        for testsuite in testsuites:
            for testcase in testsuite.findall('testcase'):
                test_name = testcase.get('name', '')
                class_name = testcase.get('classname', '')
                duration = float(testcase.get('time', 0))
                
                failure = testcase.find('failure')
                error = testcase.find('error')
                skipped = testcase.find('skipped')
                
                if failure is not None:
                    status = 'failed'
                    failure_message = failure.get('message', '') or failure.text
                elif error is not None:
                    status = 'error'
                    failure_message = error.get('message', '') or error.text
                elif skipped is not None:
                    status = 'skipped'
                    failure_message = None
                else:
                    status = 'passed'
                    failure_message = None
                
                result = TestResult(
                    test_name=test_name,
                    class_name=class_name if class_name else None,
                    status=status,
                    duration=duration,
                    failure_message=failure_message,
                    commit_sha=commit_sha,
                    build_id=build_id,
                    timestamp=timestamp
                )
                
                results.append(result)
        
        return results


class GitHubActionsClient:
    """Fetch test results from GitHub Actions."""
    
    def __init__(self, token: Optional[str] = None):
        self.token = token or settings.GITHUB_TOKEN
        if not self.token:
            raise ValueError("GitHub token is required")
        
        self.github = Github(self.token)
    
    def fetch_workflow_runs(
        self,
        repo_full_name: str,
        branch: str = "main",
        limit: int = 50
    ) -> List[Dict]:
        """Fetch recent workflow runs for a repository."""
        repo = self.github.get_repo(repo_full_name)
        
        workflows = repo.get_workflows()
        all_runs = []
        
        for workflow in workflows:
            runs = workflow.get_runs(branch=branch)
            
            count = 0
            for run in runs:
                if count >= limit:
                    break
                
                all_runs.append({
                    'id': run.id,
                    'name': workflow.name,
                    'status': run.status,
                    'conclusion': run.conclusion,
                    'commit_sha': run.head_sha,
                    'created_at': run.created_at,
                    'updated_at': run.updated_at,
                    'run_number': run.run_number,
                    'run_url': run.html_url,
                })
                count += 1
        
        return sorted(all_runs, key=lambda x: x['created_at'], reverse=True)[:limit]
    
    def fetch_artifacts_for_run(self, repo_full_name: str, run_id: int) -> List[Dict]:
        """Fetch artifacts (including test reports) for a workflow run."""
        repo = self.github.get_repo(repo_full_name)
        run = repo.get_workflow_run(run_id)
        
        artifacts = []
        for artifact in run.get_artifacts():
            artifacts.append({
                'id': artifact.id,
                'name': artifact.name,
                'size': artifact.size_in_bytes,
                'download_url': artifact.archive_download_url,
                'created_at': artifact.created_at,
                'expired': artifact.expired,
            })
        
        return artifacts
    
    def download_artifact(self, repo_full_name: str, artifact_id: int, output_path: str) -> bool:
        """Download an artifact (requires authentication)."""
        url = f"https://api.github.com/repos/{repo_full_name}/actions/artifacts/{artifact_id}/zip"
        
        headers = {
            'Authorization': f'token {self.token}',
            'Accept': 'application/vnd.github.v3+json',
        }
        
        response = requests.get(url, headers=headers, stream=True)
        
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        
        return False
    
    def get_test_files_from_repo(
        self,
        repo_full_name: str,
        branch: str = "main",
        test_patterns: List[str] = None
    ) -> Dict[str, str]:
        """Fetch test source files from repository."""
        if test_patterns is None:
            test_patterns = [
                '**/test_*.py',
                '**/*_test.py',
                '**/test*.java',
                '**/*Test.java',
                '**/*.test.js',
                '**/*.test.ts',
                '**/*.spec.js',
                '**/*.spec.ts',
            ]
        
        repo = self.github.get_repo(repo_full_name)
        
        test_files = {}
        
        try:
            contents = repo.get_contents("", ref=branch)
            self._search_test_files(repo, contents, test_patterns, test_files, branch)
        except Exception as e:
            print(f"Error fetching test files: {e}")
        
        return test_files
    
    def _search_test_files(
        self,
        repo,
        contents,
        patterns: List[str],
        test_files: Dict[str, str],
        branch: str,
        max_depth: int = 5,
        current_depth: int = 0
    ):
        """Recursively search for test files."""
        if current_depth >= max_depth:
            return
        
        for content in contents:
            if content.type == "dir":
                try:
                    subcontents = repo.get_contents(content.path, ref=branch)
                    self._search_test_files(
                        repo, subcontents, patterns, test_files, branch,
                        max_depth, current_depth + 1
                    )
                except Exception:
                    continue
            else:
                # Simple pattern matching
                file_name = content.name.lower()
                if any([
                    file_name.startswith('test_'),
                    file_name.endswith('_test.py'),
                    file_name.endswith('test.java'),
                    file_name.endswith('.test.js'),
                    file_name.endswith('.test.ts'),
                    file_name.endswith('.spec.js'),
                    file_name.endswith('.spec.ts'),
                ]):
                    try:
                        file_content = repo.get_contents(content.path, ref=branch)
                        test_files[content.path] = file_content.decoded_content.decode('utf-8')
                    except Exception:
                        continue


class DataIngestionPipeline:
    """Orchestrate data ingestion from multiple sources."""
    
    def __init__(self, github_token: Optional[str] = None):
        self.junit_parser = JUnitParser()
        self.github_client = GitHubActionsClient(token=github_token) if github_token else None
    
    def ingest_from_local(self, junit_xml_dir: str) -> List[TestResult]:
        """Ingest test results from local JUnit XML files."""
        results = []
        
        xml_dir = Path(junit_xml_dir)
        for xml_file in xml_dir.glob("**/*.xml"):
            try:
                file_results = self.junit_parser.parse_file(str(xml_file))
                results.extend(file_results)
            except Exception as e:
                print(f"Error parsing {xml_file}: {e}")
        
        return results
    
    def ingest_from_github(
        self,
        repo_full_name: str,
        branch: str = "main",
        num_runs: int = 50
    ) -> tuple[List[TestResult], Dict[str, str]]:
        """Ingest test results and source code from GitHub Actions."""
        if not self.github_client:
            raise ValueError("GitHub client not initialized")
        
        # Fetch workflow runs
        runs = self.github_client.fetch_workflow_runs(repo_full_name, branch, num_runs)
        
        # Fetch test source files
        test_files = self.github_client.get_test_files_from_repo(repo_full_name, branch)
        
        # For now, return runs metadata (actual artifact download would be implemented)
        # In production, you'd download artifacts and parse JUnit XMLs
        results = []
        
        return results, test_files
