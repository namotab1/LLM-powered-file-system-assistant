import os

import pytest

import fs_tools
from tests.helpers import make_blank_pdf, make_docx, make_encrypted_pdf, make_pdf


# ------------------------------------------------------------------ read_file
class TestReadFile:
    def test_reads_text_file_with_metadata(self, workspace):
        (workspace / "a.txt").write_text("Hello resume world", encoding="utf-8")

        result = fs_tools.read_file("a.txt")

        assert result["success"] is True
        assert result["content"] == "Hello resume world"
        meta = result["metadata"]
        assert meta["file_name"] == "a.txt"
        assert meta["file_type"] == "txt"
        assert meta["size_bytes"] == 18
        assert meta["word_count"] == 3
        assert meta["char_count"] == 18
        assert "modified" in meta

    def test_reads_pdf(self, workspace):
        make_pdf(workspace / "cv.pdf", "Jane Roe\nPython developer with 5 years of experience")

        result = fs_tools.read_file("cv.pdf")

        assert result["success"] is True
        assert "Python developer" in result["content"]
        assert result["metadata"]["file_type"] == "pdf"
        assert result["metadata"]["page_count"] == 1

    def test_reads_docx_including_table_text(self, workspace):
        make_docx(workspace / "cv.docx", ["Sam Lee", "Backend engineer"], table_rows=[("Other", "Basic Python scripting")])

        result = fs_tools.read_file("cv.docx")

        assert result["success"] is True
        assert "Backend engineer" in result["content"]
        assert "Basic Python scripting" in result["content"]  # text that lives in a table
        assert result["metadata"]["table_count"] == 1

    def test_non_utf8_text_file_is_still_readable(self, workspace):
        (workspace / "old.txt").write_bytes("Résumé of José".encode("latin-1"))

        result = fs_tools.read_file("old.txt")

        assert result["success"] is True
        assert "Résumé" in result["content"]

    def test_missing_file(self, workspace):
        result = fs_tools.read_file("nope.pdf")

        assert result == {"success": False, "error": "File not found: 'nope.pdf'.", "error_type": "FileNotFound"}

    def test_directory_is_not_a_file(self, workspace):
        (workspace / "resumes").mkdir()

        result = fs_tools.read_file("resumes")

        assert result["success"] is False
        assert result["error_type"] == "NotAFile"

    def test_unsupported_type(self, workspace):
        (workspace / "tool.exe").write_bytes(b"MZ")

        result = fs_tools.read_file("tool.exe")

        assert result["success"] is False
        assert result["error_type"] == "UnsupportedFileType"
        assert ".pdf" in result["error"]

    def test_corrupt_pdf_is_reported_not_raised(self, workspace):
        (workspace / "bad.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")

        result = fs_tools.read_file("bad.pdf")

        assert result["success"] is False
        assert result["error_type"] == "ExtractionError"

    def test_corrupt_docx_is_reported_not_raised(self, workspace):
        (workspace / "bad.docx").write_bytes(b"not a zip file at all")

        result = fs_tools.read_file("bad.docx")

        assert result["success"] is False
        assert result["error_type"] == "ExtractionError"

    def test_password_protected_pdf(self, workspace):
        source = make_pdf(workspace / "plain.pdf", "secret content")
        make_encrypted_pdf(workspace / "locked.pdf", source)

        result = fs_tools.read_file("locked.pdf")

        assert result["success"] is False
        assert "password" in result["error"].lower()

    def test_pdf_without_text_returns_a_warning(self, workspace):
        make_blank_pdf(workspace / "scan.pdf")

        result = fs_tools.read_file("scan.pdf")

        assert result["success"] is True
        assert result["content"] == ""
        assert "scanned" in result["metadata"]["warning"]

    def test_file_size_limit(self, workspace, monkeypatch):
        (workspace / "big.txt").write_text("x" * 100)
        monkeypatch.setattr(fs_tools, "MAX_READ_BYTES", 50)

        result = fs_tools.read_file("big.txt")

        assert result["success"] is False
        assert result["error_type"] == "FileTooLarge"


# ------------------------------------------------------------------ list_files
class TestListFiles:
    def test_lists_files_with_metadata_sorted_by_name(self, workspace):
        folder = workspace / "resumes"
        folder.mkdir()
        (folder / "b.txt").write_text("bb")
        (folder / "A.pdf").write_bytes(b"%PDF")

        files = fs_tools.list_files("resumes")

        assert [f["name"] for f in files] == ["A.pdf", "b.txt"]
        first = files[0]
        assert first["path"] == "resumes/A.pdf"
        assert first["extension"] == ".pdf"
        assert first["size_bytes"] == 4
        assert "modified" in first

    @pytest.mark.parametrize("extension", ["pdf", ".pdf", ".PDF", "*.pdf"])
    def test_extension_filter_accepts_common_spellings(self, workspace, extension):
        (workspace / "a.pdf").write_bytes(b"x")
        (workspace / "b.txt").write_text("x")

        assert [f["name"] for f in fs_tools.list_files(".", extension)] == ["a.pdf"]

    def test_skips_hidden_files_and_subdirectories(self, workspace):
        (workspace / ".gitkeep").write_text("")
        (workspace / "sub").mkdir()
        (workspace / "real.txt").write_text("x")

        assert [f["name"] for f in fs_tools.list_files(".")] == ["real.txt"]

    def test_empty_directory_returns_empty_list(self, workspace):
        (workspace / "empty").mkdir()

        assert fs_tools.list_files("empty") == []

    def test_missing_directory_raises_tool_error(self, workspace):
        with pytest.raises(fs_tools.ToolError) as info:
            fs_tools.list_files("missing")

        assert info.value.error_type == "DirectoryNotFound"

    def test_file_given_as_directory_raises_tool_error(self, workspace):
        (workspace / "a.txt").write_text("x")

        with pytest.raises(fs_tools.ToolError) as info:
            fs_tools.list_files("a.txt")

        assert info.value.error_type == "NotADirectory"


# ------------------------------------------------------------------ write_file
class TestWriteFile:
    def test_creates_file_and_parent_directories(self, workspace):
        result = fs_tools.write_file("summaries/deep/john.md", "# John\nSummary")

        assert result["success"] is True
        assert result["filepath"] == "summaries/deep/john.md"
        assert result["created"] is True and result["overwritten"] is False
        assert (workspace / "summaries/deep/john.md").read_text(encoding="utf-8") == "# John\nSummary"

    def test_reports_bytes_written_for_non_ascii_text(self, workspace):
        result = fs_tools.write_file("a.txt", "₹100")

        assert result["bytes_written"] == len("₹100".encode("utf-8")) == 6

    def test_refuses_to_overwrite_by_default(self, workspace):
        fs_tools.write_file("a.txt", "original")

        result = fs_tools.write_file("a.txt", "changed")

        assert result["success"] is False
        assert result["error_type"] == "FileExists"
        assert (workspace / "a.txt").read_text() == "original"

    def test_overwrites_when_asked(self, workspace):
        fs_tools.write_file("a.txt", "original")

        result = fs_tools.write_file("a.txt", "changed", overwrite=True)

        assert result["success"] is True and result["overwritten"] is True
        assert (workspace / "a.txt").read_text() == "changed"

    @pytest.mark.parametrize("name", ["cv.pdf", "cv.docx", "run.exe", "noextension"])
    def test_only_plain_text_formats_can_be_written(self, workspace, name):
        result = fs_tools.write_file(name, "data")

        assert result["success"] is False
        assert result["error_type"] == "UnsupportedFileType"
        assert not (workspace / name).exists()

    def test_cannot_write_over_a_directory(self, workspace):
        (workspace / "folder.txt").mkdir()

        result = fs_tools.write_file("folder.txt", "x")

        assert result["success"] is False

    def test_rejects_non_string_content(self, workspace):
        result = fs_tools.write_file("a.txt", {"not": "text"})

        assert result["success"] is False
        assert result["error_type"] == "InvalidArgument"

    def test_no_temp_file_is_left_behind(self, workspace):
        fs_tools.write_file("a.txt", "x")

        assert sorted(p.name for p in workspace.iterdir()) == ["a.txt"]


# ------------------------------------------------------------------ search_in_file
class TestSearchInFile:
    TEXT = "Alice knows Python well.\nBob prefers java.\nShe also uses PYTHON daily, and python scripts."

    def test_case_insensitive_matches_with_context_and_line_numbers(self, workspace):
        (workspace / "a.txt").write_text(self.TEXT)

        result = fs_tools.search_in_file("a.txt", "python", context_chars=10)

        assert result["success"] is True
        assert result["total_matches"] == 3
        assert [m["matched_text"] for m in result["matches"]] == ["Python", "PYTHON", "python"]
        assert [m["line_number"] for m in result["matches"]] == [1, 3, 3]
        assert "knows Python well" in result["matches"][0]["context"]
        assert result["matches"][0]["context"].startswith("...")

    def test_no_match_is_success_with_zero_matches(self, workspace):
        (workspace / "a.txt").write_text("nothing relevant")

        result = fs_tools.search_in_file("a.txt", "python")

        assert result["success"] is True
        assert result["total_matches"] == 0 and result["matches"] == []

    def test_multi_word_keyword_matches_across_line_breaks(self, workspace):
        (workspace / "a.txt").write_text("Experienced in machine\nlearning and data\n   science")

        assert fs_tools.search_in_file("a.txt", "machine learning")["total_matches"] == 1
        assert fs_tools.search_in_file("a.txt", "data science")["total_matches"] == 1

    def test_special_characters_are_matched_literally(self, workspace):
        (workspace / "a.txt").write_text("Skills: C++ and C# and (Java)")

        assert fs_tools.search_in_file("a.txt", "C++")["total_matches"] == 1
        assert fs_tools.search_in_file("a.txt", "(Java)")["total_matches"] == 1

    def test_match_cap_still_reports_the_true_total(self, workspace):
        (workspace / "a.txt").write_text("python " * 50)

        result = fs_tools.search_in_file("a.txt", "python", max_matches=5)

        assert result["total_matches"] == 50
        assert result["returned_matches"] == 5 and len(result["matches"]) == 5

    def test_searches_pdf_and_docx(self, workspace):
        make_pdf(workspace / "a.pdf", "Senior Python engineer")
        make_docx(workspace / "a.docx", ["Python tester"])

        assert fs_tools.search_in_file("a.pdf", "python")["total_matches"] == 1
        assert fs_tools.search_in_file("a.docx", "PYTHON")["total_matches"] == 1

    def test_missing_file_returns_the_read_error(self, workspace):
        result = fs_tools.search_in_file("missing.txt", "python")

        assert result["success"] is False
        assert result["error_type"] == "FileNotFound"

    @pytest.mark.parametrize("keyword", ["", "   ", None])
    def test_empty_keyword_is_rejected(self, workspace, keyword):
        (workspace / "a.txt").write_text("text")

        result = fs_tools.search_in_file("a.txt", keyword)

        assert result["success"] is False
        assert result["error_type"] == "InvalidArgument"


# ------------------------------------------------------------------ workspace sandbox
class TestSandbox:
    @pytest.mark.parametrize("path", ["../secret.txt", "resumes/../../secret.txt", "a/b/../../../secret.txt"])
    def test_parent_traversal_is_blocked_for_every_tool(self, workspace, path):
        (workspace.parent / "secret.txt").write_text("top secret")

        assert fs_tools.read_file(path)["error_type"] == "PathOutsideWorkspace"
        assert fs_tools.write_file(path, "x", overwrite=True)["error_type"] == "PathOutsideWorkspace"
        assert fs_tools.search_in_file(path, "secret")["error_type"] == "PathOutsideWorkspace"
        with pytest.raises(fs_tools.ToolError):
            fs_tools.list_files(path)
        assert (workspace.parent / "secret.txt").read_text() == "top secret"

    def test_absolute_path_outside_the_workspace_is_blocked(self, workspace, tmp_path):
        outside = tmp_path / "outside.txt"
        outside.write_text("nope")

        assert fs_tools.read_file(str(outside))["error_type"] == "PathOutsideWorkspace"

    def test_absolute_path_inside_the_workspace_is_allowed(self, workspace):
        (workspace / "a.txt").write_text("inside")

        assert fs_tools.read_file(str(workspace / "a.txt"))["content"] == "inside"

    def test_symlink_pointing_outside_is_blocked(self, workspace, tmp_path):
        outside = tmp_path / "outside.txt"
        outside.write_text("nope")
        try:
            os.symlink(outside, workspace / "link.txt")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available on this system")

        assert fs_tools.read_file("link.txt")["error_type"] == "PathOutsideWorkspace"

    @pytest.mark.parametrize("path", ["", "   ", None, 123])
    def test_invalid_paths_are_rejected(self, workspace, path):
        assert fs_tools.read_file(path)["error_type"] == "InvalidArgument"

    def test_root_itself_can_be_listed(self, workspace):
        (workspace / "a.txt").write_text("x")

        assert [f["name"] for f in fs_tools.list_files(".")] == ["a.txt"]
