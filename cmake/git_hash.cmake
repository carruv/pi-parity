# Writes OUT with `#define PI_PARITY_GIT "<hash>[-modified]"` at every build (the file changes only if the value does).
# Without a .git folder (source archive made with tools/make_archive.sh) the hash is read from the file GIT_HASH.
execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY ${SRC} OUTPUT_VARIABLE HASH
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE STATUS)
if(STATUS EQUAL 0 AND HASH)
  execute_process(COMMAND git status --porcelain -- src CMakeLists.txt cmake WORKING_DIRECTORY ${SRC}
                  OUTPUT_VARIABLE CHANGES OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(CHANGES)
    set(HASH "${HASH}-modified")
  endif()
elseif(EXISTS ${SRC}/GIT_HASH)
  file(READ ${SRC}/GIT_HASH HASH)
  string(STRIP "${HASH}" HASH)
else()
  set(HASH "unknown")
endif()
file(WRITE ${OUT}.tmp "#define PI_PARITY_GIT \"${HASH}\"\n")
execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different ${OUT}.tmp ${OUT})
file(REMOVE ${OUT}.tmp)
