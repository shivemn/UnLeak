"""Trace: an invisible, keyed mark that ties each shared copy to its recipient.

The server never stores who received what. It issues a random mark ID, embeds it,
signs a receipt binding the ID to the file, and forgets. The user keeps the
receipt; only the receipt turns a decoded mark ID back into a name.
"""
