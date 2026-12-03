from chatup.config import Settings
from langmem.store.postgres import PostgresStore

def build_store(
    settings: Settings,
) -> tuple[PostgresStore, AbstractContextManager[PostgresStore]]:
    store_cm = PostgresStore.from_conn_string(settings.database_url)
    store = store_cm.__enter__()
    store.setup()
    return store, store_cm
