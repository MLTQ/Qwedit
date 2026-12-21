add_library(qwedit_serve STATIC
  http_server.cpp
)
target_link_libraries(qwedit_serve PUBLIC
  qwedit_core
  qwedit_moss
  Threads::Threads
)
