# SSO and SAML Setup

Single sign-on with SAML is available on Enterprise plans. A workspace admin opens Settings, then Security, then SSO, and enters the identity provider metadata URL or uploads the SAML metadata XML file.

After saving, copy the ACS URL and Entity ID shown in the SSO settings into your identity provider, such as Okta or Microsoft Entra ID. Assign users to the application in the identity provider, then test sign-in with a non-admin account before enforcing SSO for everyone.

If SAML sign-in fails with an audience or issuer error, check that the Entity ID in the identity provider exactly matches the value in SSO settings, including the https scheme. Clock skew greater than five minutes between servers can also cause assertion validation failures.
