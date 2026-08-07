# Short SHA (plus -dirty) of the git checkout at <dir>, or "unknown".
#
# Resolved at configure time, so it goes stale if you commit without reconfiguring. Good enough
# for provenance of a library that changes rarely; the run's own commit comes from
# cmake_git_version_tracking, which re-checks at build time.
function(mst_benchmark_support_git_version dir out_var)
  set(result "unknown")
  find_package(Git QUIET)
  if(GIT_FOUND AND IS_DIRECTORY "${dir}")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${dir}" rev-parse --short HEAD
      OUTPUT_VARIABLE sha
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE rc)
    if(rc EQUAL 0)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${dir}" status --porcelain --untracked-files=no
        OUTPUT_VARIABLE dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(dirty STREQUAL "")
        set(result "${sha}")
      else()
        set(result "${sha}-dirty")
      endif()
    endif()
  endif()
  set(${out_var} "${result}" PARENT_SCOPE)
endfunction()
