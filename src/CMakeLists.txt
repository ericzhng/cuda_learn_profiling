# Discover all .cu examples under src/ (excluding src/common)
file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cu"
)

foreach(CUDA_SRC ${CUDA_SOURCES})
    get_filename_component(TARGET_NAME "${CUDA_SRC}" NAME_WE)

    add_executable(${TARGET_NAME} "${CUDA_SRC}")
    target_link_libraries(${TARGET_NAME} PRIVATE cuda_common)

    if(WIN32 AND DEFINED GLUT_DLL_PATH AND EXISTS "${GLUT_DLL_PATH}")
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${GLUT_DLL_PATH}"
                "$<TARGET_FILE_DIR:${TARGET_NAME}>"
            COMMENT "Copying ${GLUT_DLL_NAME} to $<TARGET_FILE_DIR:${TARGET_NAME}>"
        )
    endif()
endforeach()
